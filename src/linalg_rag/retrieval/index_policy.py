"""D45, applied (D54): worked solutions do not enter the retrieval index.

The decision has existed since before there was an index. What has not existed
is any code that applies it --- `INDEX_EXCLUDED_ROLES` sat in `types.py` with a
test asserting its contents and nothing reading it. A rule enforced by nobody is
a rule the first index would have broken.

**Why it could not be applied before.** A `Retriever` is handed chunks, not
units, so whatever a chunk does not record about its own contents the index
cannot check. Severance always carried the unit's role; containment carried a
bare id. So a chunk lying *inside* a solution was detectable and a chunk that
swallowed one whole was not --- and the second is the commoner shape at any
realistic chunk size. `ContainedUnit` closes that, and this module is what the
closing was for.

**The cost is a measurement, not bookkeeping.** Dropping a chunk that merely
clips a solution also discards the legitimate text beside it, and how much is
discarded depends on the chunk size: a wide window straddles more solution
boundaries than a narrow one. That is a cost D45 imposes *unequally across RQ1's
arms*, so it is reported per arm. On the GAL exercise book the exclusion is not
marginal --- worked solutions are 59.3% of the characters that sit inside units
--- which is exactly why the number has to travel with the comparison rather
than be assumed small.

**A residual, declared.** This is a rule about roles the *extractor* assigned.
`PassthroughExtractor` labels everything `UNKNOWN`, so a corpus ingested through
it has no solutions to exclude and the check passes while excluding nothing.
That is the same hole `experiments/rq1_chunking/config.yaml` already declares
about that extractor, and no number may be produced through it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from pydantic import Field

from linalg_rag.types import INDEX_EXCLUDED_ROLES, Chunk, FrozenModel, StructuralRole

__all__ = [
    "ExcludedRoleInIndexError",
    "IndexExclusionReport",
    "excluded_roles_in",
    "indexable_chunks",
]


class ExcludedRoleInIndexError(RuntimeError):
    """A chunk carrying an excluded role reached the index (D45).

    Raised rather than silently dropped. Dropping would conceal a pipeline that
    forgot to filter, and the counts reported alongside the run would then be
    wrong with nothing able to detect it. The filter is the enforcement point;
    this error is a detector for a step that was skipped.
    """


class IndexExclusionReport(FrozenModel):
    """What D45 removed, in counts a results file may carry.

    Counts only --- no ids, no text --- so this is safe to write anywhere. The
    per-role breakdown is kept rather than a single total because "excluded a
    solution" and "excluded something else" would be different findings if
    `INDEX_EXCLUDED_ROLES` ever grew, and a single number could not tell them
    apart afterwards.
    """

    n_considered: int = Field(ge=0)
    n_indexable: int = Field(ge=0)
    n_excluded: int = Field(ge=0)
    characters_excluded: int = Field(ge=0)
    excluded_by_role: Mapping[str, int] = Field(default_factory=dict)

    @property
    def excluded_fraction(self) -> float | None:
        """Share of chunks dropped, or ``None`` when nothing was considered.

        ``None`` rather than ``0.0`` for an empty input, the distinction
        `recall_at_k` already makes: no chunks is not the same as no exclusions.
        """
        if self.n_considered == 0:
            return None
        return self.n_excluded / self.n_considered


def excluded_roles_in(chunk: Chunk) -> tuple[StructuralRole, ...]:
    """Excluded roles this chunk touches, whether contained or severed.

    Both halves are read. A chunk that *contains* a whole worked solution and a
    chunk that *cuts* one are the same leak: retrieving half a solution still
    hands the reader the answer.
    """
    roles = {unit.role for unit in chunk.contained_units}
    roles |= {unit.role for unit in chunk.severed_units}
    return tuple(sorted(roles & INDEX_EXCLUDED_ROLES, key=lambda role: role.value))


def indexable_chunks(
    chunks: Sequence[Chunk],
) -> tuple[tuple[Chunk, ...], IndexExclusionReport]:
    """Split ``chunks`` into what may be indexed and a report of what may not.

    Conservative on purpose: a chunk touching an excluded role at all is dropped
    whole, rather than trimmed to the part that is allowed. Trimming would change
    the chunk's boundaries after the chunker chose them, which would make the
    strategy under test not the strategy that ran.
    """
    keep: list[Chunk] = []
    by_role: dict[str, int] = {}
    characters = 0

    for chunk in chunks:
        excluded = excluded_roles_in(chunk)
        if not excluded:
            keep.append(chunk)
            continue
        characters += chunk.n_characters
        for role in excluded:
            by_role[role.value] = by_role.get(role.value, 0) + 1

    report = IndexExclusionReport(
        n_considered=len(chunks),
        n_indexable=len(keep),
        n_excluded=len(chunks) - len(keep),
        characters_excluded=characters,
        excluded_by_role=dict(sorted(by_role.items())),
    )
    return tuple(keep), report
