"""RQ4's long-context arm: the corpus in the prompt, no retrieval (D109, D110).

`RetrievingSolutionGenerator` hands the generator what a retriever surfaced. This
hands it the corpus itself --- both GAL books with the worked solutions removed,
exactly the regions the index keeps (D45) --- and asks the same question RQ1's
downstream half asks: does the solution come out more correct?

**Four arrangements, and only one thing moves between them** (D110). In
`BOOK_ORDER` the books stand as the course teaches them, theory first. In the
other three the units the book's author cites in the item's solution (D55) are
taken out of where they stand and put at the start, in the middle or at the end
of the corpus; everything else keeps its order. The cited units are moved alone,
never their chapter: a chapter is up to a quarter of the context, and moving it
would change *how much* moves together with *where*. So the three moved
arrangements hold the same text and differ in its position only.

**The problem always follows the corpus**, so `RELEVANT_LAST` means adjacent to
the problem, and the text says so. **The middle** is the unit boundary nearest to
half of the remaining corpus in tokens --- tokens of the generator's own
tokenizer, supplied by the caller as the character offset where each token
starts, so this module imports no tokenizer and names no model.

**Wrapped, not subclassed**, for the reason `retrieved.py` gives: what changes is
the problem text handed to the model, and nothing about how a solution is written
or formalised. Phase B never sees the corpus --- it receives the steps --- so the
corpus is paid for once per item, in phase A.

**Corpus text never leaves the process.** The record written per item carries
unit ids, counts and offsets; the context itself goes only into the request.
"""

from __future__ import annotations

import bisect
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any

from linalg_rag.config import canonical_hash, describe_component
from linalg_rag.protocols import SolutionGenerator
from linalg_rag.types import FrozenModel, Solution

__all__ = [
    "SEPARATOR",
    "BookText",
    "CorpusContext",
    "LongContextRecord",
    "LongContextSolutionGenerator",
    "Position",
]

#: How kept regions, books and moved units are joined. The same string
#: `scripts/rq4_corpus_tokens.py` counted with, so the measured corpus and the
#: prompted one are the same text.
SEPARATOR = "\n\n"

#: The framing `RetrievingSolutionGenerator` puts around retrieved chunks, word
#: for word: the RAG arm and this one must differ in what the material is, not in
#: how the model is told what it is. `tests/test_long_context.py` pins the match.
HEADER = (
    "MATERIALE DI RIFERIMENTO dal libro di testo del corso. "
    "Non e' la domanda: usalo se serve a risolvere il problema che segue.\n\n"
)
FOOTER = "\n\n=== FINE DEL MATERIALE DI RIFERIMENTO ===\n\n"


class Position(StrEnum):
    """Where the cited units stand in the context (D110)."""

    BOOK_ORDER = "book_order"
    RELEVANT_FIRST = "relevant_first"
    RELEVANT_MIDDLE = "relevant_middle"
    RELEVANT_LAST = "relevant_last"


class BookText(FrozenModel):
    """One book as the arm receives it: its kept regions and its units' spans.

    ``regions`` are half-open spans of ``text`` that survive D45, in order.
    ``units`` maps a unit id to its span in ``text``; only units whose start
    lies in a kept region become boundaries or can be moved.
    """

    document_id: str
    text: str
    regions: tuple[tuple[int, int], ...]
    units: Mapping[str, tuple[int, int]]


class LongContextRecord(FrozenModel):
    """What one item's context was, by id and count --- never by text."""

    item_id: str
    position: Position
    context_characters: int
    #: Units taken out of the book and placed at `position`. Empty in
    #: `BOOK_ORDER`, where nothing moves.
    moved_units: tuple[str, ...]
    moved_characters: int
    #: Tokens of corpus before the cited material: where it was inserted in the
    #: moved arrangements, where it already stood in `BOOK_ORDER`. `None` for an
    #: item with no judgement in `BOOK_ORDER`, where nothing is cited.
    cited_token_offset: int | None


class CorpusContext:
    """The books in context order, with the arithmetic D110's arrangements need.

    Built once per run: the context in `BOOK_ORDER` is one string shared by every
    item, and ``token_starts`` --- the character offset at which each token of
    that string begins, under the generator's tokenizer --- is computed once over
    it. Everything else is bisection.
    """

    def __init__(self, books: Sequence[BookText], token_starts: Sequence[int]) -> None:
        if not books:
            raise ValueError("a long context needs at least one book")
        pieces: list[str] = []
        self._unit_spans: dict[str, tuple[int, int]] = {}
        boundaries: set[int] = set()
        for book in books:
            for start, end in book.regions:
                if not book.text[start:end].strip():
                    continue
                at = sum(map(len, pieces)) + len(SEPARATOR) * len(pieces)
                boundaries.add(at)
                boundaries.update(self._place_units(book, start, end, at - start))
                pieces.append(book.text[start:end])
        self.text = SEPARATOR.join(pieces)
        self._boundaries = sorted(boundaries | {len(self.text)})
        self._token_starts = list(token_starts)
        if self._token_starts != sorted(self._token_starts):
            raise ValueError("token_starts must be ascending character offsets")

    def _place_units(self, book: BookText, start: int, end: int, shift: int) -> set[int]:
        """Record the context span of every unit starting in ``[start, end)``,
        and return their edges as boundaries."""
        edges: set[int] = set()
        for unit_id, (unit_start, unit_end) in book.units.items():
            if start <= unit_start < end:
                span = (unit_start + shift, min(unit_end, end) + shift)
                self._unit_spans[unit_id] = span
                edges.update(span)
        return edges

    @property
    def tokens(self) -> int:
        return len(self._token_starts)

    def tokens_before(self, offset: int) -> int:
        """Tokens that start before character ``offset`` of the book-order text."""
        return bisect.bisect_left(self._token_starts, offset)

    def spans_for(self, unit_ids: Sequence[str]) -> list[tuple[int, int]]:
        """The cited units' spans, merged where they overlap, in book order.

        Refuses a unit the context does not hold: a judgement pointing at a
        worked solution or at another book would be moved as nothing, and the
        arrangement would silently equal `BOOK_ORDER`.
        """
        missing = [unit_id for unit_id in unit_ids if unit_id not in self._unit_spans]
        if missing:
            raise KeyError(f"units not in the long context: {missing}")
        merged: list[list[int]] = []
        for start, end in sorted(self._unit_spans[unit_id] for unit_id in unit_ids):
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        return [(start, end) for start, end in merged]

    def arrange(self, unit_ids: Sequence[str], position: Position) -> tuple[str, int, int | None]:
        """The corpus text for one item, its moved characters, and the cited offset."""
        if position is Position.BOOK_ORDER:
            if not unit_ids:
                return self.text, 0, None
            return self.text, 0, self.tokens_before(self.spans_for(unit_ids)[0][0])
        if not unit_ids:
            raise ValueError(f"{position.value} moves the cited units, and this item cites none")

        spans = self.spans_for(unit_ids)
        moved = SEPARATOR.join(self.text[start:end] for start, end in spans)
        kept = self._complement(spans)
        if position is Position.RELEVANT_FIRST:
            return f"{moved}{SEPARATOR}{self._join(kept)}", len(moved), 0
        if position is Position.RELEVANT_LAST:
            removed = sum(self.tokens_before(e) - self.tokens_before(s) for s, e in spans)
            return f"{self._join(kept)}{SEPARATOR}{moved}", len(moved), self.tokens - removed
        cut, offset = self._middle(spans)
        head = self._join([(a, min(b, cut)) for a, b in kept if a < cut])
        tail = self._join([(max(a, cut), b) for a, b in kept if b > cut])
        return f"{head}{SEPARATOR}{moved}{SEPARATOR}{tail}", len(moved), offset

    def _complement(self, spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
        """The spans of the book-order text left once ``spans`` are taken out."""
        edges = [0, *(edge for span in spans for edge in span), len(self.text)]
        pairs = zip(edges[::2], edges[1::2], strict=True)
        return [(start, end) for start, end in pairs if end > start]

    def _join(self, ranges: Sequence[tuple[int, int]]) -> str:
        """Text ranges joined by the separator, empty ones dropped."""
        return SEPARATOR.join(
            self.text[a:b].strip("\n") for a, b in ranges if self.text[a:b].strip()
        )

    def _middle(self, spans: Sequence[tuple[int, int]]) -> tuple[int, int]:
        """The boundary nearest half of the corpus left once ``spans`` are removed.

        A boundary inside a removed span is not a place in the remaining text, so
        it is skipped. Returns the boundary as a book-order character offset and
        the tokens of remaining corpus before it.
        """
        removed_tokens = [self.tokens_before(e) - self.tokens_before(s) for s, e in spans]
        half = (self.tokens - sum(removed_tokens)) / 2
        best: tuple[float, int, int] | None = None
        for boundary in self._boundaries:
            if any(s < boundary < e for s, e in spans):
                continue
            before = self.tokens_before(boundary) - sum(
                n for (s, e), n in zip(spans, removed_tokens, strict=True) if e <= boundary
            )
            distance = abs(before - half)
            if best is None or distance < best[0]:
                best = (distance, boundary, before)
        assert best is not None  # len(text) is always a boundary
        return best[1], best[2]


class LongContextSolutionGenerator:
    """Implements ``SolutionGenerator`` by prepending the arranged corpus.

    Not registered under the `agent` stage, for the reason
    `RetrievingSolutionGenerator` is not: its corpus is built during the run from
    the extracted books and the tokenizer, which no `ComponentConfig` names.
    `scripts/rq4_long_context.py` wires it.
    """

    component_name = "agent"

    def __init__(
        self,
        *,
        generator: SolutionGenerator,
        corpus: CorpusContext,
        position: Position,
        cited: Mapping[str, Sequence[str]],
    ) -> None:
        self.generator = generator
        self.corpus = corpus
        self.position = Position(position)
        self.cited = {item_id: tuple(units) for item_id, units in cited.items()}
        self._records: list[LongContextRecord] = []
        self._params: Mapping[str, object] = {
            "position": self.position.value,
            "inner": type(generator).__name__,
            "corpus_characters": len(corpus.text),
            "corpus_tokens": corpus.tokens,
            "judged_items": len(self.cited),
        }

    @property
    def records(self) -> Sequence[LongContextRecord]:
        return tuple(self._records)

    def solve(
        self,
        problem: str,
        *,
        item_id: str | None = None,
        n_sub_answers: int | None = None,
    ) -> Solution:
        """Arrange the corpus for ``item_id``, then hand it and the problem on.

        An item with no judgement is refused in the three moved arrangements
        rather than solved in book order: a cell labelled `relevant_middle` that
        quietly contained book-order items would be a mixture of two conditions.
        The runner keeps those items out of the moved cells.
        """
        identifier = item_id or "unknown"
        units = self.cited.get(identifier, ())
        text, moved_characters, offset = self.corpus.arrange(units, self.position)
        context = f"{HEADER}{text}{FOOTER}"
        self._records.append(
            LongContextRecord(
                item_id=identifier,
                position=self.position,
                context_characters=len(context),
                moved_units=() if self.position is Position.BOOK_ORDER else units,
                moved_characters=moved_characters,
                cited_token_offset=offset,
            )
        )
        return self.generator.solve(
            f"{context}{problem}", item_id=item_id, n_sub_answers=n_sub_answers
        )

    def _provenance(self) -> Any:
        return describe_component(
            self,
            self._params,
            component="agent",
            config_hash=canonical_hash(dict(self._params)),
        )
