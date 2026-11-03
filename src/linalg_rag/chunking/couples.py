"""Adjacent didactic couples --- computed once, for the statistic and the chunker.

`scripts/corpus_stats.py` measured these first, to answer whether a chunker that
kept a theorem with its proof would have anything to hold on to. It does: 45.1%
of theorems in the theory book are immediately followed by a proof, and the
couple runs a median of 750 characters. `chunking/unit_aware.py` now acts on the
answer (D56).

Two implementations of "which units are a couple" would let the measurement and
the chunker disagree --- the statistic would say a strategy could preserve N
couples while the strategy preserved a different N, and the discrepancy would
read as a chunking result. So the pairing lives here and both callers use it.

**Adjacency is between consecutive *non-prose* units.** `LatexExtractor` emits a
PROSE unit for every stretch between environments, so two coupled units are
almost never literally adjacent; measuring literal adjacency reported **zero**
exercise-solution couples in a book holding 576 exercises and 371 solutions. The
span therefore runs from the start of the first unit to the end of the second and
*includes* the connective prose, because a chunk that kept the couple together
would have to carry it too.

**These are facts about text order, never relations.** D11 refuses to infer
`PROOF_OF` from adjacency --- that would need an invented confidence number ---
and nothing here overturns it. A chunker may decline to cut between two units
that sit next to each other without claiming one proves the other.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import NamedTuple

from linalg_rag.types import DIDACTIC_PAIRS, ExtractedUnit, StructuralRole

__all__ = ["Couple", "couple_spans"]


class Couple(NamedTuple):
    """One adjacent occurrence of a `DIDACTIC_PAIRS` pattern, as offsets."""

    antecedent: StructuralRole
    consequent: StructuralRole
    char_start: int
    char_end: int

    @property
    def n_characters(self) -> int:
        return self.char_end - self.char_start


def couple_spans(
    units: Sequence[ExtractedUnit],
    patterns: Sequence[tuple[StructuralRole, StructuralRole]] = DIDACTIC_PAIRS,
) -> tuple[Couple, ...]:
    """Every place a pattern's consequent is the next non-prose unit after its antecedent.

    In document order, and possibly overlapping: THEOREM->PROOF and
    THEOREM->EXAMPLE are both patterns, and one theorem can only have one next
    unit, but a PROOF can itself be the antecedent of nothing while an EXERCISE
    followed by a WORKED_SOLUTION followed by another EXERCISE yields two
    couples sharing no text. Callers that need disjoint spans must merge them.
    """
    ordered = [
        u for u in sorted(units, key=lambda u: u.char_start) if u.role is not StructuralRole.PROSE
    ]
    wanted = set(patterns)
    return tuple(
        Couple(first.role, second.role, first.char_start, second.char_end)
        for first, second in itertools.pairwise(ordered)
        if (first.role, second.role) in wanted
    )
