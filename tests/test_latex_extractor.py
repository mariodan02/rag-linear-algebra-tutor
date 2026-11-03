"""LaTeX structure extraction.

All fixtures are synthetic LaTeX written for these tests. No corpus text
appears here.
"""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import pytest

from linalg_rag.ingestion import LatexExtractor
from linalg_rag.ingestion.latex import DEFAULT_ROLE_MAP, EXERCISE_BOOK_ROLE_MAP
from linalg_rag.types import SourceDocument, StructuralRole, UnitRelation

SYNTHETIC_DOC = r"""
\documentclass{article}
\usepackage{amsmath}
\begin{document}

\chapter{Synthetic Chapter}

Connective prose that belongs to no environment.

\begin{definition}
\label{def:synthetic}
A synthetic placeholder object is one defined only for this test.
\end{definition}

\begin{theorem}
\label{thm:synthetic}
For the synthetic matrix $[[1,0],[0,1]]$ the placeholder property holds.
\begin{equation*}
1 = 1
\end{equation*}
\end{theorem}

\begin{proof}
Immediate from Definition \ref{def:synthetic} and Theorem \ref{thm:synthetic}.
\end{proof}

\begin{exercise}
Verify the placeholder property for the synthetic matrix.
\end{exercise}

\end{document}
Trailing material after the document ends.
"""


@pytest.fixture
def latex_file(tmp_path: Path) -> Path:
    path = tmp_path / "synthetic.tex"
    path.write_text(SYNTHETIC_DOC, encoding="utf-8")
    return path


def _extract(document: SourceDocument, path: Path, **kwargs: object):  # type: ignore[no-untyped-def]
    return LatexExtractor(**kwargs).extract(document, path)  # type: ignore[arg-type]


class TestStructureFromMarkup:
    def test_roles_come_from_environments(self, document: SourceDocument, latex_file: Path) -> None:
        units = _extract(document, latex_file).units
        roles = [u.role for u in units if u.role is not StructuralRole.PROSE]

        assert roles == [
            StructuralRole.DEFINITION,
            StructuralRole.THEOREM,
            StructuralRole.PROOF,
            StructuralRole.EXERCISE,
        ]

    def test_markup_derived_roles_are_certain(
        self, document: SourceDocument, latex_file: Path
    ) -> None:
        # 1.0 is a fact about the source, not a guess: the environment says so.
        units = _extract(document, latex_file).units
        environment_units = [u for u in units if u.inference_method.startswith("latex-environment")]

        assert environment_units
        assert all(u.role_confidence == 1.0 for u in environment_units)

    def test_prose_gaps_carry_no_confidence(
        self, document: SourceDocument, latex_file: Path
    ) -> None:
        units = _extract(document, latex_file).units
        gaps = [u for u in units if u.inference_method == "latex-gap:prose"]

        assert gaps
        assert all(u.role_confidence == 0.0 for u in gaps)

    def test_original_environment_is_preserved(
        self, document: SourceDocument, latex_file: Path
    ) -> None:
        # THEOREM is a collapse of theorem/proposition/corollary/lemma; the
        # original name must survive so the collapse is reversible.
        units = _extract(document, latex_file).units
        theorem = next(u for u in units if u.role is StructuralRole.THEOREM)

        assert "latex-env:theorem" in theorem.flags

    def test_sectioning_context_is_recorded(
        self, document: SourceDocument, latex_file: Path
    ) -> None:
        units = _extract(document, latex_file).units
        definition = next(u for u in units if u.role is StructuralRole.DEFINITION)

        assert "chapter:Synthetic Chapter" in definition.flags

    def test_every_enclosing_level_is_recorded_not_only_the_nearest(
        self, document: SourceDocument, tmp_path: Path
    ) -> None:
        """A unit deep in a subsection used to keep the subsection and lose the
        chapter --- and the chapter carries the word a query is likely to share,
        while a subsection is often called `Esercizi`."""
        source = tmp_path / "nested.tex"
        source.write_text(
            r"\begin{document}"
            r"\chapter{Autovalori}"
            r"\section{Diagonalizzazione}"
            r"\subsection{Esercizi}"
            r"\begin{definition}D\end{definition}"
            r"\end{document}",
            encoding="utf-8",
        )
        units = _extract(document, source).units
        definition = next(u for u in units if u.role is StructuralRole.DEFINITION)

        assert "chapter:Autovalori" in definition.flags
        assert "section:Diagonalizzazione" in definition.flags
        assert "subsection:Esercizi" in definition.flags

    def test_a_new_section_closes_the_subsection_before_it(
        self, document: SourceDocument, tmp_path: Path
    ) -> None:
        """The falsification: keeping every heading seen so far, rather than
        those in force, would file a unit under a subsection it left."""
        source = tmp_path / "closed.tex"
        source.write_text(
            r"\begin{document}"
            r"\chapter{Autovalori}"
            r"\section{Diagonalizzazione}"
            r"\subsection{Esercizi}"
            r"\section{Forme quadratiche}"
            r"\begin{definition}D\end{definition}"
            r"\end{document}",
            encoding="utf-8",
        )
        units = _extract(document, source).units
        definition = next(u for u in units if u.role is StructuralRole.DEFINITION)

        assert "section:Forme quadratiche" in definition.flags
        assert not [flag for flag in definition.flags if flag.startswith("subsection:")]

    def test_theorem_like_environments_collapse_onto_theorem(
        self, document: SourceDocument, tmp_path: Path
    ) -> None:
        source = tmp_path / "s.tex"
        source.write_text(
            r"\begin{document}"
            r"\begin{proposition}P\end{proposition}"
            r"\begin{corollary}C\end{corollary}"
            r"\begin{lemma}L\end{lemma}"
            r"\end{document}",
            encoding="utf-8",
        )
        units = _extract(document, source).units

        assert [u.role for u in units] == [StructuralRole.THEOREM] * 3
        assert [u.flags[0] for u in units] == [
            "latex-env:proposition",
            "latex-env:corollary",
            "latex-env:lemma",
        ]


class TestNestingAndBoundaries:
    def test_math_inside_a_theorem_is_not_a_separate_unit(
        self, document: SourceDocument, latex_file: Path
    ) -> None:
        # Emitting the equation separately would double-count its characters.
        output = _extract(document, latex_file)

        assert not any("equation" in "".join(u.flags) for u in output.units)
        theorem = next(u for u in output.units if u.role is StructuralRole.THEOREM)
        assert "1 = 1" in theorem.text

    def test_units_never_overlap_and_are_ordered(
        self, document: SourceDocument, latex_file: Path
    ) -> None:
        units = _extract(document, latex_file).units

        for earlier, later in pairwise(units):
            assert earlier.char_end <= later.char_start

    def test_offsets_index_into_the_returned_text(
        self, document: SourceDocument, latex_file: Path
    ) -> None:
        output = _extract(document, latex_file)

        for unit in output.units:
            assert output.text[unit.char_start : unit.char_end] == unit.text

    def test_preamble_and_trailing_material_are_dropped(
        self, document: SourceDocument, latex_file: Path
    ) -> None:
        output = _extract(document, latex_file)

        assert "documentclass" not in output.text
        assert "Trailing material" not in output.text

    def test_nested_same_name_environments_match_correctly(
        self, document: SourceDocument, tmp_path: Path
    ) -> None:
        source = tmp_path / "s.tex"
        source.write_text(
            r"\begin{document}"
            r"\begin{proof}outer \begin{proof}inner\end{proof} tail\end{proof}"
            r"\end{document}",
            encoding="utf-8",
        )
        units = _extract(document, source).units

        assert len(units) == 1
        assert "tail" in units[0].text

    def test_unterminated_environment_is_reported_not_repaired(
        self, document: SourceDocument, tmp_path: Path
    ) -> None:
        source = tmp_path / "s.tex"
        source.write_text(
            r"\begin{document}\begin{theorem}never closed\end{document}", encoding="utf-8"
        )
        output = _extract(document, source)

        assert not any(u.role is StructuralRole.THEOREM for u in output.units)
        assert any("unterminated" in w for w in output.report.warnings)


class TestCrossReferences:
    def test_ref_edges_are_resolved_to_units(
        self, document: SourceDocument, latex_file: Path
    ) -> None:
        units = _extract(document, latex_file).units
        by_id = {u.unit_id: u for u in units}
        proof = next(u for u in units if u.role is StructuralRole.PROOF)

        targets = {by_id[link.target_unit_id].role for link in proof.links}

        assert targets == {StructuralRole.DEFINITION, StructuralRole.THEOREM}
        assert all(link.relation is UnitRelation.REFERENCES for link in proof.links)

    def test_explicit_edges_are_certain(self, document: SourceDocument, latex_file: Path) -> None:
        units = _extract(document, latex_file).units
        proof = next(u for u in units if u.role is StructuralRole.PROOF)

        assert all(link.confidence == 1.0 for link in proof.links)

    def test_adjacency_is_not_turned_into_a_proof_of_edge(
        self, document: SourceDocument, latex_file: Path
    ) -> None:
        # A proof following a theorem usually proves it, but "usually" would
        # need a confidence number, and that number would be invented.
        units = _extract(document, latex_file).units
        relations = {link.relation for u in units for link in u.links}

        assert UnitRelation.PROOF_OF not in relations

    def test_a_unit_does_not_reference_itself(
        self, document: SourceDocument, latex_file: Path
    ) -> None:
        units = _extract(document, latex_file).units

        assert all(link.target_unit_id != u.unit_id for u in units for link in u.links)


class TestEncodingAndPages:
    def test_latin1_source_is_read_when_declared(
        self, document: SourceDocument, tmp_path: Path
    ) -> None:
        source = tmp_path / "s.tex"
        source.write_bytes(
            "\\begin{document}\\begin{definition}perch\u00e8\\end{definition}\\end{document}".encode(
                "latin-1"
            )
        )
        units = _extract(document, source, encoding="latin-1").units

        assert "perch\u00e8" in units[0].text

    def test_encoding_is_not_guessed(self, document: SourceDocument, tmp_path: Path) -> None:
        # A wrong decode shifts every offset and corrupts every chunk boundary,
        # so failing loudly beats a silent fallback.
        source = tmp_path / "s.tex"
        source.write_bytes("\\begin{document}perch\u00e8\\end{document}".encode("latin-1"))

        with pytest.raises(UnicodeDecodeError, match="ISO-8859-1"):
            _extract(document, source)

    def test_pages_are_unknown_not_faked(self, document: SourceDocument, latex_file: Path) -> None:
        output = _extract(document, latex_file)

        assert all(u.page_start is None and u.page_end is None for u in output.units)
        assert any("no page attribution" in w for w in output.report.warnings)

    def test_pdf_is_refused(self, document: SourceDocument, tmp_path: Path) -> None:
        pdf = tmp_path / "s.pdf"
        pdf.write_bytes(b"%PDF-1.4")

        with pytest.raises(NotImplementedError, match="not PDF"):
            _extract(document, pdf)


class TestProvenance:
    def test_role_map_is_part_of_the_config_hash(
        self, document: SourceDocument, latex_file: Path
    ) -> None:
        # Two runs that mapped `remark` differently are different extractions.
        default = _extract(document, latex_file).provenance
        altered = _extract(
            document,
            latex_file,
            role_map={"remark": StructuralRole.EXAMPLE},
        ).provenance

        assert default.config_hash != altered.config_hash

    def test_report_counts_match_the_units(
        self, document: SourceDocument, latex_file: Path
    ) -> None:
        output = _extract(document, latex_file)

        assert output.report.units_extracted == len(output.units)
        assert sum(output.report.units_by_role.values()) == len(output.units)
        assert output.report.characters_extracted == len(output.text)


class TestExerciseBookRoleMap:
    """`proof` means different things in the two GAL documents.

    The textbook proves theorems in it; the exercise book solves exercises in it.
    They sit at opposite ends of the verifiability stratification, so which map
    applies is a fact about the source rather than a heuristic.
    """

    SOURCE = (
        "\\begin{document}\n"
        "\\begin{exercise}Compute the determinant.\\end{exercise}\n"
        "\\begin{proof}The determinant is $-2$.\\end{proof}\n"
        "\\end{document}\n"
    )

    def _roles(self, tmp_path: Path, role_map: object) -> list[StructuralRole]:
        source = tmp_path / "doc.tex"
        source.write_bytes(self.SOURCE.encode("iso-8859-1"))
        document = SourceDocument(
            document_id="d",
            relative_path="doc.tex",
            sha256="0" * 64,
            page_count=1,
        )
        extractor = LatexExtractor(role_map=role_map)  # type: ignore[arg-type]
        output = extractor.extract(document, source)
        return [u.role for u in output.units if u.role is not StructuralRole.PROSE]

    def test_the_default_map_reads_proof_as_a_proof(self, tmp_path: Path) -> None:
        assert StructuralRole.PROOF in self._roles(tmp_path, DEFAULT_ROLE_MAP)

    def test_the_exercise_book_map_reads_it_as_a_worked_solution(self, tmp_path: Path) -> None:
        roles = self._roles(tmp_path, EXERCISE_BOOK_ROLE_MAP)
        assert StructuralRole.WORKED_SOLUTION in roles
        assert StructuralRole.PROOF not in roles

    def test_the_two_maps_differ_only_where_the_book_gives_a_word_another_job(
        self,
    ) -> None:
        """Two entries, both document-specific rather than general.

        `proof` holds worked solutions in this book, not proofs (D19). `problem`
        is the shared setup that several `exercise` sub-questions hang off, not
        an exercise itself --- and collapsing those two loses the grouping that
        says which solution answers which question. Anything else differing
        would mean the override had grown into a second general map.
        """
        differing = {
            key
            for key in set(DEFAULT_ROLE_MAP) | set(EXERCISE_BOOK_ROLE_MAP)
            if DEFAULT_ROLE_MAP.get(key) is not EXERCISE_BOOK_ROLE_MAP.get(key)
        }
        assert differing == {"proof", "problem"}

    def test_the_default_map_still_reads_problem_as_an_exercise(self) -> None:
        """In a document that does not use the two together, `\\begin{problem}`
        really is an exercise. The override is about this book, not about LaTeX."""
        assert DEFAULT_ROLE_MAP["problem"] is StructuralRole.EXERCISE
        assert EXERCISE_BOOK_ROLE_MAP["problem"] is StructuralRole.PROBLEM_STATEMENT
