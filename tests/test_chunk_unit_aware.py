"""RQ1's treatment arms, and the test that says the comparison is real.

`test_the_two_arms_differ_on_the_case_the_experiment_is_about` is the one to
read first. Two arms that never disagreed would produce two columns of a table
and no finding, and a couple rule that silently never fired would look exactly
like a couple rule that did not help.
"""

from __future__ import annotations

import hashlib
import itertools
from pathlib import Path

import pytest

from linalg_rag.chunking import (
    FixedSizeChunker,
    UnitAwareChunker,
    couple_spans,
    indexable_regions,
)
from linalg_rag.models.registry import build_component
from linalg_rag.types import (
    ComponentProvenance,
    ExtractedUnit,
    SourceDocument,
    StructuralRole,
)

ROOT = Path(__file__).resolve().parent.parent
BOOK = ROOT / "data" / "raw" / "LibroEse2011_ISBNCorretto_VF.tex"
THEORY_BOOK = ROOT / "data" / "raw" / "algebra-lineare-2ndEditionVF.tex"
JUDGEMENTS = ROOT / "eval_sets" / "gal" / "relevance.yaml"

PROVENANCE = ComponentProvenance(component="extractor", implementation="t", config_hash="h")


def unit(unit_id: str, start: int, end: int, role: StructuralRole) -> ExtractedUnit:
    return ExtractedUnit(
        unit_id=unit_id,
        document_id="d",
        text="x" * (end - start),
        char_start=start,
        char_end=end,
        role=role,
        role_confidence=1.0,
        inference_method="test",
        provenance=PROVENANCE,
    )


def document() -> SourceDocument:
    return SourceDocument(document_id="d", relative_path="x.tex", sha256="0" * 64)


class TestRefusals:
    def test_tokens_name_the_decision_rather_than_being_unavailable(self) -> None:
        with pytest.raises(NotImplementedError, match="D102"):
            UnitAwareChunker(max_characters=100, size_unit="tokens")

    def test_preserving_couples_without_a_ceiling_is_refused(self) -> None:
        """An unbounded couple emits a chunk no encoder reads, so the arm would
        measure truncation rather than chunking."""
        with pytest.raises(ValueError, match="couple_ceiling"):
            UnitAwareChunker(max_characters=100, preserve_couples=True)

    def test_a_ceiling_below_the_budget_can_never_bind(self) -> None:
        with pytest.raises(ValueError, match="at least max_characters"):
            UnitAwareChunker(max_characters=100, preserve_couples=True, couple_ceiling=50)

    def test_a_ceiling_nothing_would_read_is_refused(self) -> None:
        with pytest.raises(ValueError, match="preserve_couples is False"):
            UnitAwareChunker(max_characters=100, couple_ceiling=500)

    def test_overlap_must_let_the_fallback_advance(self) -> None:
        with pytest.raises(ValueError, match="never advances"):
            UnitAwareChunker(max_characters=100, overlap=100)


class TestTheArmsAreNamed:
    def test_the_flag_selects_the_strategy_label(self) -> None:
        assert UnitAwareChunker(max_characters=100).strategy_name == "unit_atomic"
        assert (
            UnitAwareChunker(
                max_characters=100, preserve_couples=True, couple_ceiling=200
            ).strategy_name
            == "unit_couples"
        )

    def test_the_two_arms_do_not_collide_in_an_index(self) -> None:
        """One index may hold several arms; colliding ids would silently make
        one arm's chunk answer for another's."""
        text = "x" * 300
        units = [
            unit("a", 0, 150, StructuralRole.THEOREM),
            unit("b", 150, 300, StructuralRole.PROOF),
        ]
        atomic = UnitAwareChunker(max_characters=200).chunk(document(), text, units).chunks
        couples = (
            UnitAwareChunker(max_characters=200, preserve_couples=True, couple_ceiling=400)
            .chunk(document(), text, units)
            .chunks
        )
        assert not ({c.chunk_id for c in atomic} & {c.chunk_id for c in couples})

    def test_the_registry_can_build_both_arms(self) -> None:
        """Registration is an import side effect: a module missing from
        `IMPLEMENTATION_MODULES` is unreachable from a config."""
        from linalg_rag.config import ComponentConfig

        built = build_component(
            "chunker",
            ComponentConfig(kind="unit_aware", params={"max_characters": 512}),
        )
        assert isinstance(built, UnitAwareChunker)
        assert built.strategy_name == "unit_atomic"


class TestUnitBoundaries:
    def test_a_unit_that_fits_the_budget_is_never_cut(self) -> None:
        text = "x" * 400
        units = [
            unit("p1", 0, 90, StructuralRole.PROSE),
            unit("t", 90, 290, StructuralRole.THEOREM),
            unit("p2", 290, 400, StructuralRole.PROSE),
        ]
        chunks = UnitAwareChunker(max_characters=250).chunk(document(), text, units).chunks
        assert not any(s.unit_id == "t" for c in chunks for s in c.severed_units)
        assert any(c.unit_id == "t" for c in chunks for c in c.contained_units)

    def test_the_baseline_cuts_the_same_theorem(self) -> None:
        """The control for the test above: without the strategy, the same input
        severs the unit, so the assertion is about the chunker and not about a
        theorem that happened to fit."""
        text = "x" * 400
        units = [
            unit("p1", 0, 90, StructuralRole.PROSE),
            unit("t", 90, 290, StructuralRole.THEOREM),
            unit("p2", 290, 400, StructuralRole.PROSE),
        ]
        chunks = FixedSizeChunker(chunk_size=250).chunk(document(), text, units).chunks
        assert any(s.unit_id == "t" for c in chunks for s in c.severed_units)

    def test_consecutive_short_units_are_merged_up_to_the_budget(self) -> None:
        text = "x" * 300
        units = [unit(f"u{i}", i * 50, (i + 1) * 50, StructuralRole.EXERCISE) for i in range(6)]
        chunks = UnitAwareChunker(max_characters=120).chunk(document(), text, units).chunks
        assert [(c.char_start, c.char_end) for c in chunks] == [(0, 100), (100, 200), (200, 300)]

    def test_a_unit_longer_than_the_budget_is_windowed_not_emitted_whole(self) -> None:
        """More than a third of the theory book is undifferentiated prose. A
        strategy that could not cut it would emit one chunk per chapter."""
        text = "x" * 500
        units = [unit("prose", 0, 500, StructuralRole.PROSE)]
        chunks = UnitAwareChunker(max_characters=200).chunk(document(), text, units).chunks
        assert [(c.char_start, c.char_end) for c in chunks] == [(0, 200), (200, 400), (400, 500)]

    def test_the_fallback_honours_overlap_and_nothing_else_does(self) -> None:
        """Overlap is the baseline's answer to an arbitrary cut, and the
        fallback is the only place this strategy makes one."""
        text = "x" * 500
        units = [
            unit("prose", 0, 300, StructuralRole.PROSE),
            unit("a", 300, 400, StructuralRole.THEOREM),
            unit("b", 400, 500, StructuralRole.PROOF),
        ]
        chunks = (
            UnitAwareChunker(max_characters=200, overlap=50).chunk(document(), text, units).chunks
        )
        spans = [(c.char_start, c.char_end) for c in chunks]
        assert spans[:2] == [(0, 200), (150, 300)]  # windowed, with the seam
        assert spans[2:] == [(300, 500)]  # boundaries: no seam needed

    def test_no_chunk_falls_inside_an_excluded_span(self) -> None:
        text = "x" * 300
        units = [
            unit("t", 0, 100, StructuralRole.THEOREM),
            unit("s", 100, 200, StructuralRole.WORKED_SOLUTION),
            unit("e", 200, 300, StructuralRole.EXERCISE),
        ]
        regions = indexable_regions(units, len(text))
        chunks = (
            UnitAwareChunker(max_characters=400)
            .chunk(document(), text, units, regions=regions)
            .chunks
        )
        for chunk in chunks:
            assert chunk.char_end <= 100 or chunk.char_start >= 200, chunk.chunk_id

    def test_offsets_stay_absolute(self) -> None:
        """The assertion that catches the whole class of offset bug: slicing the
        *document* at a chunk's own offsets must reproduce the chunk."""
        text = "".join(str(i % 10) for i in range(600))
        units = [
            unit("a", 0, 100, StructuralRole.THEOREM),
            unit("s", 100, 250, StructuralRole.WORKED_SOLUTION),
            unit("b", 250, 600, StructuralRole.PROSE),
        ]
        regions = indexable_regions(units, len(text))
        chunks = (
            UnitAwareChunker(max_characters=120)
            .chunk(document(), text, units, regions=regions)
            .chunks
        )
        assert chunks
        for chunk in chunks:
            assert text[chunk.char_start : chunk.char_end] == chunk.text, chunk.chunk_id

    def test_ordinals_run_once_across_the_document(self) -> None:
        text = "x" * 600
        units = [
            unit("a", 0, 100, StructuralRole.THEOREM),
            unit("s", 100, 250, StructuralRole.WORKED_SOLUTION),
            unit("b", 250, 600, StructuralRole.PROSE),
        ]
        regions = indexable_regions(units, len(text))
        chunks = (
            UnitAwareChunker(max_characters=120)
            .chunk(document(), text, units, regions=regions)
            .chunks
        )
        assert [c.ordinal for c in chunks] == list(range(len(chunks)))
        assert len({c.chunk_id for c in chunks}) == len(chunks)

    def test_an_empty_region_list_yields_no_chunks(self) -> None:
        chunks = (
            UnitAwareChunker(max_characters=100)
            .chunk(
                document(),
                "x" * 100,
                [unit("s", 0, 100, StructuralRole.WORKED_SOLUTION)],
                regions=[],
            )
            .chunks
        )
        assert chunks == ()

    def test_overlapping_units_neither_double_count_nor_leave_a_hole(self) -> None:
        """Nested environments overlap. A segmentation built by clipping badly
        would emit chunks that repeat text or skip it, and nothing would raise."""
        text = "x" * 300
        units = [
            unit("outer", 0, 200, StructuralRole.THEOREM),
            unit("inner", 50, 120, StructuralRole.EXAMPLE),
        ]
        chunks = UnitAwareChunker(max_characters=60).chunk(document(), text, units).chunks
        spans = [(c.char_start, c.char_end) for c in chunks]
        assert spans[0][0] == 0 and spans[-1][1] == 300
        for (_, end), (start, _) in itertools.pairwise(spans):
            assert end == start, spans


class TestCouplePreservation:
    def paired(self) -> tuple[str, list[ExtractedUnit]]:
        """A theorem, connective prose, and its proof --- the shape the book has."""
        text = "x" * 400
        units = [
            unit("t", 0, 120, StructuralRole.THEOREM),
            unit("gap", 120, 140, StructuralRole.PROSE),
            unit("p", 140, 260, StructuralRole.PROOF),
            unit("tail", 260, 400, StructuralRole.PROSE),
        ]
        return text, units

    def test_the_couple_is_there_to_be_preserved(self) -> None:
        """Adjacency is between consecutive *non-prose* units; literal adjacency
        would find nothing here, which is the defect `couple_spans` documents."""
        _, units = self.paired()
        couples = couple_spans(units)
        assert [(c.char_start, c.char_end) for c in couples] == [(0, 260)]

    def test_the_two_arms_differ_on_the_case_the_experiment_is_about(self) -> None:
        """RQ1's finding lives or dies here. The same input, one rule apart: the
        atomic arm cuts between theorem and proof because the budget says so,
        the couples arm overshoots the budget rather than cut."""
        text, units = self.paired()
        atomic = UnitAwareChunker(max_characters=200).chunk(document(), text, units).chunks
        couples = (
            UnitAwareChunker(max_characters=200, preserve_couples=True, couple_ceiling=400)
            .chunk(document(), text, units)
            .chunks
        )

        def together(chunks: tuple[object, ...]) -> bool:
            return any(
                {"t", "p"} <= {c.unit_id for c in chunk.contained_units}  # type: ignore[attr-defined]
                for chunk in chunks
            )

        assert not together(atomic)
        assert together(couples)

    def test_the_ceiling_binds_rather_than_emitting_an_unbounded_chunk(self) -> None:
        """A pathologically wide couple is severed. The ceiling is the point at
        which preserving one costs more than the severance it avoids."""
        text = "x" * 3000
        units = [
            unit("t", 0, 1400, StructuralRole.THEOREM),
            unit("p", 1400, 3000, StructuralRole.PROOF),
        ]
        chunks = (
            UnitAwareChunker(max_characters=1500, preserve_couples=True, couple_ceiling=2000)
            .chunk(document(), text, units)
            .chunks
        )
        assert max(c.n_characters for c in chunks) <= 2000
        assert not any({"t", "p"} <= {u.unit_id for u in c.contained_units} for c in chunks)

    def chain(self) -> tuple[str, list[ExtractedUnit]]:
        """Exercise, solution, exercise, solution --- the shape that runs for
        pages in the exercise book, and the one both `_protected` defects hid in.

        Consecutive couples *touch*: (0,200), (200,400), ... They share no
        character, so nothing may coalesce them.
        """
        text = "x" * 1200
        units = [
            unit(
                f"u{i}",
                i * 100,
                (i + 1) * 100,
                StructuralRole.EXERCISE if i % 2 == 0 else StructuralRole.WORKED_SOLUTION,
            )
            for i in range(12)
        ]
        return text, units

    def test_a_chain_does_not_lose_the_protection_of_its_members(self) -> None:
        """The first defect: the union of the chain exceeded the ceiling, so
        every couple in it was dropped and arm B's rule switched itself off
        exactly where couples are commonest."""
        _, units = self.chain()
        chunker = UnitAwareChunker(max_characters=250, preserve_couples=True, couple_ceiling=400)
        protected = chunker._protected(units, [(0, 1200)])
        assert len(protected) == 6, protected
        assert protected[0] == (0, 200)

    def test_the_gap_between_two_couples_is_a_legal_cut(self) -> None:
        """The second defect: merging coalesced touching couples into one span,
        so position 200 --- the best cut available, between two couples --- was
        reported as splitting one, and the chunker cut *inside* a couple
        instead."""
        _, units = self.chain()
        chunker = UnitAwareChunker(max_characters=250, preserve_couples=True, couple_ceiling=400)
        protected = chunker._protected(units, [(0, 1200)])
        assert not chunker._splits_a_couple(200, protected)
        assert chunker._splits_a_couple(100, protected)

    def test_the_chain_is_cut_between_couples_and_never_inside_one(self) -> None:
        """Specifically the over-protecting variant, read off the chunks.

        Worth stating what this does and does not catch. Against the shipped
        defect it passes anyway: with no protection at all the greedy packer
        happens to stop at 200 because the budget says so. It is the *merge
        without a ceiling* variant it rules out --- there the whole chain becomes
        one protected span, position 200 reads as splitting a couple, and the
        chunker overshoots to 300 and cuts inside the next one. The two tests
        above are the ones that fail against the shipped defect.
        """
        text, units = self.chain()
        chunks = (
            UnitAwareChunker(max_characters=250, preserve_couples=True, couple_ceiling=400)
            .chunk(document(), text, units)
            .chunks
        )
        boundaries = {c.char_start for c in chunks} | {c.char_end for c in chunks}
        assert not (boundaries & {100, 300, 500, 700, 900, 1100}), (
            f"a boundary falls inside a couple: {sorted(boundaries)}"
        )

    def test_a_chain_of_couples_cannot_bind_an_arbitrarily_wide_chunk(self) -> None:
        """Exercise, solution, exercise, solution runs for pages. Merged
        protection is re-checked against the ceiling, or one chain would protect
        a whole chapter."""
        text = "x" * 1200
        units = [
            unit(f"u{i}", i * 100, (i + 1) * 100, StructuralRole.EXERCISE)
            if i % 2 == 0
            else unit(f"u{i}", i * 100, (i + 1) * 100, StructuralRole.WORKED_SOLUTION)
            for i in range(12)
        ]
        chunks = (
            UnitAwareChunker(max_characters=250, preserve_couples=True, couple_ceiling=400)
            .chunk(document(), text, units)
            .chunks
        )
        assert max(c.n_characters for c in chunks) <= 400

    def test_the_arms_agree_where_no_couple_is_at_stake(self) -> None:
        """The rule must fire only on couples, or the comparison is between two
        strategies rather than between one rule and its absence."""
        text = "x" * 600
        units = [unit(f"u{i}", i * 100, (i + 1) * 100, StructuralRole.PROSE) for i in range(6)]
        atomic = UnitAwareChunker(max_characters=250).chunk(document(), text, units).chunks
        couples = (
            UnitAwareChunker(max_characters=250, preserve_couples=True, couple_ceiling=500)
            .chunk(document(), text, units)
            .chunks
        )
        assert [(c.char_start, c.char_end) for c in atomic] == [
            (c.char_start, c.char_end) for c in couples
        ]


@pytest.mark.skipif(
    not BOOK.is_file() or not JUDGEMENTS.is_file(),
    reason="the exercise book is not in this checkout",
)
class TestOnTheCorpus:
    """The properties that decide whether the arms are comparable at all."""

    def corpus(self) -> tuple[SourceDocument, str, list[ExtractedUnit]]:
        from linalg_rag.ingestion.latex import EXERCISE_BOOK_ROLE_MAP, LatexExtractor

        doc = SourceDocument(
            document_id="gal_libro_esercizi_2011",
            relative_path="raw/LibroEse2011_ISBNCorretto_VF.tex",
            sha256=hashlib.sha256(BOOK.read_bytes()).hexdigest(),
        )
        extracted = LatexExtractor(encoding="iso-8859-1", role_map=EXERCISE_BOOK_ROLE_MAP).extract(
            doc, BOOK
        )
        return doc, extracted.text, list(extracted.units)

    def arms(self, size: int) -> dict[str, UnitAwareChunker]:
        return {
            "unit_atomic": UnitAwareChunker(max_characters=size, overlap=size // 5),
            "unit_couples": UnitAwareChunker(
                max_characters=size,
                overlap=size // 5,
                preserve_couples=True,
                couple_ceiling=size * 2,
            ),
        }

    @pytest.mark.parametrize("size", [256, 512, 1024])
    def test_every_judged_unit_is_reachable_at_every_arm(self, size: int) -> None:
        """If an arm's ceiling is lower than another's they are scored against
        different denominators, and the difference between them is not about
        chunking. This is the check that made the first RQ1 figure false."""
        from linalg_rag.evaluation.relevance import load_relevance
        from linalg_rag.retrieval.index_policy import indexable_chunks

        doc, text, units = self.corpus()
        regions = indexable_regions(units, len(text))
        judgements = load_relevance(JUDGEMENTS)
        judged = {u for item in judgements.judged_items() for u in judgements.units_for(item)}

        for name, chunker in self.arms(size).items():
            chunks = chunker.chunk(doc, text, units, regions=regions).chunks
            kept, report = indexable_chunks(chunks)
            assert report.n_excluded == 0, f"{name}@{size}: D45 dropped {report.n_excluded} chunks"
            reachable = {
                unit_id
                for chunk in kept
                for unit_id in (
                    {c.unit_id for c in chunk.contained_units}
                    | {s.unit_id for s in chunk.severed_units}
                )
            }
            assert not judged - reachable, (
                f"{name}@{size}: {len(judged - reachable)} judged units unreachable"
            )

    @pytest.mark.parametrize("size", [256, 512, 1024])
    def test_on_the_exercise_book_the_couple_arm_is_the_atomic_arm(self, size: int) -> None:
        """The finding that constrains what arm B can claim, pinned as a test.

        Every one of the exercise book's 141 adjacent couples has a
        `worked_solution` as its consequent --- 74 theorem->solution, 67
        problem->solution --- and D45 removes every worked solution from the
        index *before* chunking. **Zero couples survive**, so on this book the
        rule has nothing to fire on and the two arms are identical by
        construction.

        Without this test the comparison would print two equal columns and be
        read as "preserving couples does not help retrieval", which is not what
        was measured. It was not measured at all here.
        """
        doc, text, units = self.corpus()
        regions = indexable_regions(units, len(text))
        surviving = [
            couple
            for couple in couple_spans(units)
            if any(a <= couple.char_start and couple.char_end <= b for a, b in regions)
        ]
        assert not surviving, f"{len(surviving)} couples survive D45; the arms may now differ"

        arms = self.arms(size)
        spans = {
            name: [
                (c.char_start, c.char_end)
                for c in chunker.chunk(doc, text, units, regions=regions).chunks
            ]
            for name, chunker in arms.items()
        }
        assert spans["unit_atomic"] == spans["unit_couples"]


@pytest.mark.skipif(not THEORY_BOOK.is_file(), reason="the theory book is not in this checkout")
class TestWhereTheCoupleRuleActuallyFires:
    """The theory book is the only place arm B differs from arm A.

    It proves its theorems rather than solving exercises, so its couples are
    theorem->proof (23) and definition->example (7), none of which D45 touches.
    All 30 survive, at a median of 1,038 characters and a maximum of 3,039 ---
    so preserving one has a bounded, known cost.
    """

    def corpus(self) -> tuple[SourceDocument, str, list[ExtractedUnit]]:
        from linalg_rag.ingestion.latex import DEFAULT_ROLE_MAP, LatexExtractor

        doc = SourceDocument(
            document_id="gal_teoria_2002",
            relative_path="raw/algebra-lineare-2ndEditionVF.tex",
            sha256=hashlib.sha256(THEORY_BOOK.read_bytes()).hexdigest(),
        )
        extracted = LatexExtractor(encoding="iso-8859-1", role_map=DEFAULT_ROLE_MAP).extract(
            doc, THEORY_BOOK
        )
        return doc, extracted.text, list(extracted.units)

    def severed_couples(self, chunker: UnitAwareChunker) -> int:
        doc, text, units = self.corpus()
        regions = indexable_regions(units, len(text))
        chunks = chunker.chunk(doc, text, units, regions=regions).chunks
        return sum(
            not any(
                chunk.char_start <= couple.char_start and couple.char_end <= chunk.char_end
                for chunk in chunks
            )
            for couple in couple_spans(units)
        )

    @pytest.mark.parametrize("size", [512, 1024])
    def test_the_couple_arm_severs_strictly_fewer_couples(self, size: int) -> None:
        """Arm B's whole claim, on the real corpus rather than on a fixture. If
        it failed, the rule would not fire on this book either and the arm would
        report a null result it had never measured."""
        atomic = UnitAwareChunker(max_characters=size, overlap=size // 5)
        couples = UnitAwareChunker(
            max_characters=size,
            overlap=size // 5,
            preserve_couples=True,
            couple_ceiling=size * 4,
        )
        assert self.severed_couples(couples) < self.severed_couples(atomic)


class TestTheOverflowArm:
    """Arm C (D75): rather than sever the unit that nearly fits, take it and
    overflow the budget by a declared amount.

    The arm exists because arms A and B fill their budget to about half, so a
    third to a half of RQ1's gap with the baseline is the packing policy rather
    than structural chunking. If these tests ever show the rule not firing, the
    arm is a duplicate of A and the comparison is between one arm and itself ---
    the failure `test_the_two_arms_differ_on_the_case_the_experiment_is_about`
    was written for, one arm along.
    """

    def _nearly_fits(self) -> tuple[str, list[ExtractedUnit]]:
        """Two units where the second overflows a 200-character budget by 40."""
        return "x" * 240, [
            unit("a", 0, 150, StructuralRole.THEOREM),
            unit("b", 150, 240, StructuralRole.EXAMPLE),
        ]

    def test_the_allowance_names_the_arm(self) -> None:
        assert UnitAwareChunker(max_characters=100).strategy_name == "unit_atomic"
        assert (
            UnitAwareChunker(max_characters=100, overflow_allowance=25).strategy_name
            == "unit_overflow"
        )

    def test_zero_allowance_is_arm_A_exactly(self) -> None:
        """The default must be byte-identical to the arm that existed before, or
        adding arm C silently moved the two arms it is compared against."""
        text, units = self._nearly_fits()
        before = UnitAwareChunker(max_characters=200).chunk(document(), text, units).chunks
        after = (
            UnitAwareChunker(max_characters=200, overflow_allowance=0)
            .chunk(document(), text, units)
            .chunks
        )
        assert [(c.char_start, c.char_end) for c in before] == [
            (c.char_start, c.char_end) for c in after
        ]

    def test_the_unit_that_nearly_fits_is_taken_whole(self) -> None:
        text, units = self._nearly_fits()
        atomic = UnitAwareChunker(max_characters=200).chunk(document(), text, units).chunks
        overflow = (
            UnitAwareChunker(max_characters=200, overflow_allowance=50)
            .chunk(document(), text, units)
            .chunks
        )
        # Arm A stops at the boundary and windows the remainder separately.
        assert len(atomic) > 1
        # Arm C takes it: one chunk, 240 characters, 40 over a 200 budget.
        assert [(c.char_start, c.char_end) for c in overflow] == [(0, 240)]

    def test_an_overflow_past_the_allowance_is_still_refused(self) -> None:
        """The allowance is a bound, not a licence: 40 over is taken at 50, and
        the same case is left alone at 20."""
        text, units = self._nearly_fits()
        chunks = (
            UnitAwareChunker(max_characters=200, overflow_allowance=20)
            .chunk(document(), text, units)
            .chunks
        )
        assert [(c.char_start, c.char_end) for c in chunks] != [(0, 240)]

    def test_no_chunk_exceeds_the_budget_plus_the_allowance(self) -> None:
        """The property the 25% choice rests on: the arm cannot come out ahead by
        being handed systematically more text than the baseline."""
        text = "x" * 1000
        units = [unit(f"u{i}", i * 100, (i + 1) * 100, StructuralRole.THEOREM) for i in range(10)]
        chunker = UnitAwareChunker(max_characters=250, overflow_allowance=62)
        for chunk in chunker.chunk(document(), text, units).chunks:
            assert chunk.char_end - chunk.char_start <= 250 + 62

    def test_a_lone_unit_that_nearly_fits_is_not_windowed_either(self) -> None:
        """The rule applies to the windowing decision as well as to packing: a
        single unit at 1.1x the budget is severed by the same policy that drops
        the next one, so honouring the allowance in one place only would make the
        arm two rules instead of one."""
        text = "x" * 220
        units = [unit("a", 0, 220, StructuralRole.THEOREM)]
        windowed = UnitAwareChunker(max_characters=200, overlap=40)
        whole = UnitAwareChunker(max_characters=200, overlap=40, overflow_allowance=50)
        assert len(windowed.chunk(document(), text, units).chunks) > 1
        assert [
            (c.char_start, c.char_end) for c in whole.chunk(document(), text, units).chunks
        ] == [(0, 220)]

    def test_an_allowance_that_could_never_bind_is_refused(self) -> None:
        """A unit longer than the budget is windowed before the rule is asked, so
        an allowance above the budget is a number that cannot bind --- and a
        parameter that cannot bind reads as a policy when it is nothing."""
        with pytest.raises(ValueError, match="may not exceed max_characters"):
            UnitAwareChunker(max_characters=100, overflow_allowance=101)
        with pytest.raises(ValueError, match="overflow_allowance must be >= 0"):
            UnitAwareChunker(max_characters=100, overflow_allowance=-1)

    def test_the_registry_builds_it_from_a_config(self) -> None:
        from linalg_rag.config import ComponentConfig

        built = build_component(
            "chunker",
            ComponentConfig(
                kind="unit_aware", params={"max_characters": 1024, "overflow_allowance": 256}
            ),
        )
        assert isinstance(built, UnitAwareChunker)
        assert built.strategy_name == "unit_overflow"
