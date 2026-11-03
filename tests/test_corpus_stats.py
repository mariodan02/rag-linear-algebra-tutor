"""Corpus statistics, on LaTeX written in this file.

Never on the corpus: the suite runs in CI where `data/` does not exist, so a test
that needed it would be a test that never runs. The severance case below is small
enough that its answer is worked out by hand in the docstring --- an extraction
statistic nobody can check by inspection is one nobody can trust.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from linalg_rag.types import ComponentProvenance, ExtractedUnit, StructuralRole


def _load() -> ModuleType:
    path = Path(__file__).resolve().parent.parent / "scripts" / "corpus_stats.py"
    spec = importlib.util.spec_from_file_location("corpus_stats", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


corpus_stats = _load()

PROVENANCE = ComponentProvenance(
    component="test", implementation="tests.test_corpus_stats", config_hash="0" * 64
)


def unit(
    unit_id: str, start: int, end: int, role: StructuralRole = StructuralRole.THEOREM
) -> ExtractedUnit:
    return ExtractedUnit(
        unit_id=unit_id,
        document_id="synthetic",
        text="x" * (end - start),
        char_start=start,
        char_end=end,
        role=role,
        role_confidence=1.0,
        inference_method="test",
        provenance=PROVENANCE,
    )


class TestNotationDensity:
    def test_inline_math_is_counted(self) -> None:
        assert corpus_stats.math_character_count("ab $x+1$ cd") == len("$x+1$")

    def test_a_math_environment_is_counted_whole(self) -> None:
        text = "before \\begin{pmatrix}1 & 2\\end{pmatrix} after"
        counted = corpus_stats.math_character_count(text)
        assert counted == len("\\begin{pmatrix}1 & 2\\end{pmatrix}")

    def test_nested_spans_are_counted_once(self) -> None:
        """A character mask, not a sum of span lengths: `$...$` inside an
        `equation` would otherwise be counted twice and the density could exceed
        one, which is not a thing a fraction may do."""
        text = "\\begin{equation}$x$\\end{equation}"
        assert corpus_stats.math_character_count(text) == len(text)
        assert corpus_stats.notation_density(text) == 1.0

    def test_layout_environments_are_not_notation(self) -> None:
        """`IGNORED_ENVIRONMENTS` also holds `itemize` and `center`. Counting
        those would inflate the density with prose."""
        text = "\\begin{itemize}\\item plain prose here\\end{itemize}"
        assert corpus_stats.math_character_count(text) == 0

    def test_empty_text_has_no_density_rather_than_zero(self) -> None:
        """Zero would claim the text is entirely prose; there is no text."""
        assert corpus_stats.notation_density("") is None


class TestPreambleStatistics:
    """What the extractor drops before the body, counted rather than asserted.

    Chapter 3 quoted the exercise book's preamble length, its `%TCIDATA` count
    and its surviving comment markers while no script produced any of the three.
    They are now columns, which is the only standing this repository grants a
    figure that is to be cited.
    """

    def write(self, tmp_path: Path, text: str) -> Path:
        path = tmp_path / "source.tex"
        # ISO-8859-1 with CRLF, as the real sources are.
        path.write_bytes(text.replace("\n", "\r\n").encode("iso-8859-1"))
        return path

    def test_the_preamble_is_measured_to_the_body_opening(self, tmp_path: Path) -> None:
        source = self.write(tmp_path, "\\documentclass{book}\n\\begin{document}\nbody\n")
        stats = corpus_stats.preamble_statistics(source)
        assert stats["preamble_characters"] == len("\\documentclass{book}\n")

    def test_line_endings_are_normalised_first(self, tmp_path: Path) -> None:
        """These sources are CRLF. Counting raw bytes would report a preamble one
        character longer per line than the one the extractor actually skips ---
        the same class of error as decoding with the wrong codec."""
        source = self.write(tmp_path, "a\nb\nc\n\\begin{document}\nbody\n")
        assert corpus_stats.preamble_statistics(source)["preamble_characters"] == len("a\nb\nc\n")

    def test_tcidata_blocks_are_counted_in_the_preamble(self, tmp_path: Path) -> None:
        source = self.write(
            tmp_path,
            "%TCIDATA{Created=2000}\n%TCIDATA{Version=5.50}\n\\begin{document}\nbody\n",
        )
        assert corpus_stats.preamble_statistics(source)["preamble_tcidata_blocks"] == 2

    def test_a_source_without_a_body_opening_is_all_preamble(self, tmp_path: Path) -> None:
        """Rather than reporting zero, which would read as "no preamble" instead
        of "no body found"."""
        source = self.write(tmp_path, "no body here\n")
        assert corpus_stats.preamble_statistics(source)["preamble_characters"] == len(
            "no body here\n"
        )

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("a % comment\n", 1),
            ("50\\% of it\n", 0),  # an escaped percent is content, not a comment
            ("% one\n% two\n", 2),
            ("no comments here\n", 0),
        ],
    )
    def test_comment_markers_ignore_escaped_percents(self, text: str, expected: int) -> None:
        assert len(corpus_stats._COMMENT_MARKER.findall(text)) == expected


class TestLengthSummary:
    def test_percentiles(self) -> None:
        summary = corpus_stats.length_summary([10, 20, 30, 40, 100])
        assert summary["n"] == 5
        assert summary["min"] == 10
        assert summary["median"] == 30
        assert summary["max"] == 100
        assert summary["total"] == 200

    def test_nothing_to_summarise_gives_nulls_not_zeros(self) -> None:
        """A zero median would read as "the units are empty" rather than "there
        are no units of this role"."""
        summary = corpus_stats.length_summary([])
        assert summary["n"] == 0
        assert summary["median"] is None


class TestSeveranceCurve:
    """Worked by hand so the numbers are checkable by reading.

    Stream of 100 characters, three units: [0,10), [45,55), [90,100).
    At size 50 the chunks are [0,50) and [50,100).
      - [0,10)   lies inside the first chunk           -> contained
      - [45,55)  straddles the boundary at 50          -> SEVERED
      - [90,100) lies inside the second chunk          -> contained
    So exactly one unit of three is severed.
    """

    def units(self) -> list[ExtractedUnit]:
        return [unit("a", 0, 10), unit("b", 45, 55), unit("c", 90, 100)]

    def test_the_hand_worked_case(self) -> None:
        (row,) = corpus_stats.severance_curve(self.units(), 100, [50])
        assert row["n_chunks"] == 2
        assert row["n_units"] == 3
        assert row["n_units_severed"] == 1
        assert row["fraction_severed"] == pytest.approx(1 / 3)

    def test_a_chunk_larger_than_the_stream_severs_nothing(self) -> None:
        (row,) = corpus_stats.severance_curve(self.units(), 100, [1000])
        assert row["n_units_severed"] == 0

    def test_a_unit_is_counted_once_however_many_chunks_cut_it(self) -> None:
        """A unit spanning three chunks is one damaged unit, not three."""
        (row,) = corpus_stats.severance_curve([unit("wide", 0, 100)], 100, [10])
        assert row["n_units_severed"] == 1

    def test_severance_is_broken_down_by_role(self) -> None:
        units = [unit("t", 45, 55, StructuralRole.THEOREM), unit("p", 0, 5, StructuralRole.PROOF)]
        (row,) = corpus_stats.severance_curve(units, 100, [50])
        assert row["severed_theorem"] == 1
        assert "severed_proof" not in row

    def test_a_non_positive_size_is_refused(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            corpus_stats.severance_curve(self.units(), 100, [0])


class TestDidacticPairs:
    """The statistic that was wrong first, and the reason it was wrong."""

    def test_prose_between_two_units_does_not_break_the_pair(self) -> None:
        """`LatexExtractor` emits a PROSE unit for every stretch between
        environments, so coupled units are almost never literally adjacent.
        Measuring literal adjacency reported zero exercise-solution couples in a
        book with 576 exercises and 371 solutions."""
        units = [
            unit("t", 0, 10, StructuralRole.THEOREM),
            unit("gap", 10, 30, StructuralRole.PROSE),
            unit("p", 30, 40, StructuralRole.PROOF),
        ]
        rows = {
            (r["antecedent"], r["consequent"]): r for r in corpus_stats.adjacent_pair_spans(units)
        }
        pair = rows[("theorem", "proof")]
        assert pair["n_adjacent_pairs"] == 1

    def test_the_span_includes_the_prose_between(self) -> None:
        """A chunk that kept the couple together would have to carry it."""
        units = [
            unit("t", 0, 10, StructuralRole.THEOREM),
            unit("gap", 10, 30, StructuralRole.PROSE),
            unit("p", 30, 40, StructuralRole.PROOF),
        ]
        rows = {
            (r["antecedent"], r["consequent"]): r for r in corpus_stats.adjacent_pair_spans(units)
        }
        assert rows[("theorem", "proof")]["median"] == 40

    def test_a_non_prose_unit_between_does_break_the_pair(self) -> None:
        """Only prose is skipped. A definition between a theorem and a proof
        means the proof does not follow the theorem."""
        units = [
            unit("t", 0, 10, StructuralRole.THEOREM),
            unit("d", 10, 20, StructuralRole.DEFINITION),
            unit("p", 20, 30, StructuralRole.PROOF),
        ]
        rows = {
            (r["antecedent"], r["consequent"]): r for r in corpus_stats.adjacent_pair_spans(units)
        }
        assert rows[("theorem", "proof")]["n_adjacent_pairs"] == 0

    def test_coverage_is_over_the_antecedents_that_exist(self) -> None:
        """The figure a locality-based chunker lives by: of all theorems, how
        many are actually followed by their proof."""
        units = [
            unit("t1", 0, 10, StructuralRole.THEOREM),
            unit("p1", 10, 20, StructuralRole.PROOF),
            unit("t2", 20, 30, StructuralRole.THEOREM),
            unit("d", 30, 40, StructuralRole.DEFINITION),
        ]
        rows = {
            (r["antecedent"], r["consequent"]): r for r in corpus_stats.adjacent_pair_spans(units)
        }
        assert rows[("theorem", "proof")]["coverage"] == pytest.approx(0.5)

    def test_both_books_couplings_are_measured(self) -> None:
        """The theory book couples theorem->proof and the exercise book
        exercise->worked_solution. A single pattern reports the wrong thing about
        whichever book it does not describe."""
        patterns = {(a.value, c.value) for a, c in corpus_stats.DIDACTIC_PAIRS}
        assert ("theorem", "proof") in patterns
        assert ("exercise", "worked_solution") in patterns


class TestTheCorpusTextGuard:
    def test_a_long_string_field_is_refused(self) -> None:
        payload = [{"document_id": "x", "leaked": "y" * 500}]
        with pytest.raises(corpus_stats.CorpusTextLeakError, match="leaked"):
            corpus_stats.emit_no_corpus_text(payload)

    def test_counts_and_role_names_pass(self) -> None:
        corpus_stats.emit_no_corpus_text(
            [{"document_id": "gal_libro_esercizi_2011", "units": 1960}]
        )

    def test_it_runs_over_every_emitted_table(self) -> None:
        """The guard is only worth having if nothing bypasses it.

        This used to grep the source for `emit_no_corpus_text(document_rows)`
        and three siblings, which broke the moment the call became a loop and
        would have passed on a call that was dead code. It is anchored to the
        structure now: `Tables.emitted` is what the guard iterates, and it must
        cover every table-shaped field, so a fifth table cannot be added and
        forgotten.
        """
        tables = corpus_stats.Tables(
            documents=[{"a": 1}],
            severance=[{"b": 2}],
            pairs=[{"c": 3}],
            benchmarks=[{"d": 4}],
            documents_without_role_map=["x"],
        )
        table_fields = {
            name for name in corpus_stats.Tables._fields if name != "documents_without_role_map"
        }
        covered = {
            name
            for name in table_fields
            if getattr(tables, name) in [list(t) for t in tables.emitted]
        }
        assert covered == table_fields, sorted(table_fields - covered)
        assert len(tables.emitted) == len(table_fields)


class TestRoleMapsAreDeclared:
    def test_the_exercise_book_is_read_with_its_own_map(self) -> None:
        """Reading it with the theory book's map labels 371 worked solutions as
        proofs, moving them from the most verifiable material in the corpus to
        the NOT-verifiable stratum (D19)."""
        from linalg_rag.ingestion.latex import EXERCISE_BOOK_ROLE_MAP

        assert corpus_stats.ROLE_MAPS["gal_libro_esercizi_2011"] is EXERCISE_BOOK_ROLE_MAP

    def test_every_declared_map_names_a_document_in_the_manifest_format(self) -> None:
        assert set(corpus_stats.ROLE_MAPS) == {
            "gal_libro_esercizi_2011",
            "gal_algebra_lineare_2ed",
        }
