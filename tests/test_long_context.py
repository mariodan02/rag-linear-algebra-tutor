"""RQ4's long-context arm arranges the corpus the way D110 says, and nothing else.

Synthetic books only: no corpus text, no tokenizer. Tokens are words here, which
is enough to pin the arithmetic --- the real tokenizer is the runner's concern.
"""

from __future__ import annotations

import re
from types import SimpleNamespace
from typing import Any

import pytest

from linalg_rag.generation.long_context import (
    FOOTER,
    HEADER,
    SEPARATOR,
    BookText,
    CorpusContext,
    LongContextSolutionGenerator,
    Position,
)
from linalg_rag.generation.retrieved import RetrievingSolutionGenerator


def _words(text: str) -> list[int]:
    return [match.start() for match in re.finditer(r"\S+", text)]


def _book(
    document_id: str, units: list[tuple[str, str]], drop: frozenset[str] = frozenset()
) -> BookText:
    """A book of units joined by newlines; units named in ``drop`` are a worked
    solution the regions leave out, as D45 does."""
    text = ""
    spans: dict[str, tuple[int, int]] = {}
    for unit_id, body in units:
        start = len(text)
        text += body
        spans[unit_id] = (start, len(text))
        text += "\n"
    regions: list[tuple[int, int]] = []
    cursor = 0
    for unit_id in sorted(drop, key=lambda u: spans[u][0]):
        start, end = spans[unit_id]
        if start > cursor:
            regions.append((cursor, start))
        cursor = end + 1
    regions.append((cursor, len(text)))
    return BookText(document_id=document_id, text=text, regions=tuple(regions), units=spans)


THEORY = _book("theory", [("t1", "teoria uno " * 5), ("t2", "teoria due " * 5)])
EXERCISES = _book(
    "exercises",
    [
        ("e1", "definizione rango " * 4),
        ("e2", "problema primo " * 3),
        ("e3", "SOLUZIONE SVOLTA " * 3),
        ("e4", "teorema dimensione " * 4),
        ("e5", "problema secondo " * 3),
    ],
    drop=frozenset({"e3"}),
)


def _corpus() -> CorpusContext:
    probe = CorpusContext([THEORY, EXERCISES], token_starts=[])
    return CorpusContext([THEORY, EXERCISES], token_starts=_words(probe.text))


class TestTheContext:
    def test_worked_solutions_are_not_in_it(self) -> None:
        assert "SOLUZIONE" not in _corpus().text

    def test_books_stand_in_the_given_order(self) -> None:
        text = _corpus().text
        assert text.index("teoria") < text.index("definizione")

    def test_a_unit_outside_the_kept_regions_cannot_be_moved(self) -> None:
        with pytest.raises(KeyError, match="e3"):
            _corpus().arrange(["e3"], Position.RELEVANT_FIRST)

    def test_token_starts_must_be_ascending(self) -> None:
        with pytest.raises(ValueError, match="ascending"):
            CorpusContext([THEORY], token_starts=[5, 1])


class TestTheArrangements:
    def test_book_order_moves_nothing_and_records_where_the_citation_stands(self) -> None:
        corpus = _corpus()
        text, moved, offset = corpus.arrange(["e4"], Position.BOOK_ORDER)
        assert text == corpus.text and moved == 0
        assert offset == len(_words(corpus.text[: corpus.text.index("teorema")]))

    def test_book_order_without_a_judgement_records_no_offset(self) -> None:
        assert _corpus().arrange([], Position.BOOK_ORDER)[2] is None

    @pytest.mark.parametrize(
        "position", [Position.RELEVANT_FIRST, Position.RELEVANT_MIDDLE, Position.RELEVANT_LAST]
    )
    def test_moved_arrangements_hold_the_same_words(self, position: Position) -> None:
        corpus = _corpus()
        text, moved, _ = corpus.arrange(["e1", "e4"], position)
        assert sorted(text.split()) == sorted(corpus.text.split())
        assert moved == len("definizione rango " * 4) + len(SEPARATOR) + len(
            "teorema dimensione " * 4
        )

    def test_first_and_last_put_the_cited_units_at_the_ends(self) -> None:
        corpus = _corpus()
        first, _, offset = corpus.arrange(["e4"], Position.RELEVANT_FIRST)
        last, _, _ = corpus.arrange(["e4"], Position.RELEVANT_LAST)
        assert first.startswith("teorema dimensione") and offset == 0
        assert last.rstrip().endswith("dimensione")

    def test_the_middle_is_the_boundary_nearest_half_the_remaining_tokens(self) -> None:
        corpus = _corpus()
        text, _, offset = corpus.arrange(["e2"], Position.RELEVANT_MIDDLE)
        before = text[: text.index("problema primo")]
        remaining = corpus.tokens - len(("problema primo " * 3).split())
        assert offset == len(before.split())
        # No unit boundary lies closer to half than the one chosen.
        assert abs(offset - remaining / 2) <= len(("definizione rango " * 4).split())

    def test_a_moved_arrangement_refuses_an_item_that_cites_nothing(self) -> None:
        with pytest.raises(ValueError, match="cites none"):
            _corpus().arrange([], Position.RELEVANT_MIDDLE)


class _Inner:
    def __init__(self) -> None:
        self.problems: list[str] = []

    def solve(self, problem: str, *, item_id: str | None = None, n_sub_answers: Any = None) -> Any:
        self.problems.append(problem)
        return SimpleNamespace(latency_ms=None)


class TestTheGenerator:
    def test_the_problem_follows_the_framed_corpus(self) -> None:
        inner = _Inner()
        generator = LongContextSolutionGenerator(
            generator=inner, corpus=_corpus(), position=Position.RELEVANT_LAST, cited={"i1": ["e4"]}
        )
        generator.solve("RISOLVI", item_id="i1")
        prompt = inner.problems[0]
        assert prompt.startswith(HEADER) and prompt.endswith(f"{FOOTER}RISOLVI")

    def test_the_record_carries_ids_and_counts_never_text(self) -> None:
        generator = LongContextSolutionGenerator(
            generator=_Inner(),
            corpus=_corpus(),
            position=Position.RELEVANT_FIRST,
            cited={"i1": ["e4"]},
        )
        generator.solve("RISOLVI", item_id="i1")
        dumped = generator.records[0].model_dump_json()
        assert "teorema" not in dumped and '"e4"' in dumped

    def test_the_prefix_is_identical_across_items_in_book_order(self) -> None:
        inner = _Inner()
        generator = LongContextSolutionGenerator(
            generator=inner,
            corpus=_corpus(),
            position=Position.BOOK_ORDER,
            cited={"i1": ["e1"], "i2": ["e4"]},
        )
        generator.solve("PRIMO", item_id="i1")
        generator.solve("SECONDO", item_id="i2")
        assert inner.problems[0].removesuffix("PRIMO") == inner.problems[1].removesuffix("SECONDO")

    def test_the_framing_is_the_rag_arms_word_for_word(self) -> None:
        inner = _Inner()
        hit = SimpleNamespace(chunk=SimpleNamespace(text="BRANO"), chunk_id="c1", score=1.0)
        retriever = SimpleNamespace(retrieve=lambda query, k: SimpleNamespace(hits=[hit]))
        RetrievingSolutionGenerator(retriever=retriever, generator=inner).solve("P", item_id="i")
        assert inner.problems[0] == f"{HEADER}BRANO{FOOTER}P"


def test_solution_is_the_inner_generators() -> None:
    """The wrapper adds nothing to the solution: cost and latency are the inner
    generator's, so the long-context arm is measured exactly as the others."""
    sentinel = SimpleNamespace(latency_ms=12.0)
    inner = SimpleNamespace(solve=lambda problem, **kwargs: sentinel)
    generator = LongContextSolutionGenerator(
        generator=inner, corpus=_corpus(), position=Position.BOOK_ORDER, cited={}
    )
    assert generator.solve("P", item_id="x") is sentinel  # type: ignore[comparison-overlap]
