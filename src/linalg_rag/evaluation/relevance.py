"""Relevance judgements, and the two ways to score a ranking against them.

The judgements are keyed on ``unit_id`` (see `scripts/build_gal_relevance.py`),
because a chunk id embeds the chunking parameters and RQ1 compares chunkings. So
scoring needs a projection from units onto whatever chunks an arm produced, and
that projection is where two decisions live.

**How a cut unit is graded.** A relevant unit is almost always longer than a
chunk --- median 666 characters against a 256-to-1000 chunk, and 249 of 260 of
them exceed 256 --- so relevance cannot mean containment. Defining it that way
would empty the judged sample in exactly the small-chunk arms and leave RQ1
comparing its arms on different samples, confounded with the thing it measures.

A chunk holding the unit whole therefore scores 1.0, and a chunk cutting it
scores the fraction it retains. That fraction is not invented for this purpose:
`SeveredUnit.retained_fraction` is already computed by the chunker's boundary
accounting, which exists so that RQ1's strategies are compared on identically
computed numbers.

**The confound this creates, and why `unit_recall_at_k` exists.** Grading that
way splits one relevant unit across several relevant chunks, and
`retrieval_metrics.recall_at_k` counts every positive grade as one relevant
document. The number of relevant chunks therefore *grows as chunk size shrinks*,
and chunk-level recall@k falls mechanically --- with no change in retrieval
quality. Read naively, RQ1 would conclude that small chunks retrieve worse when
what moved was fragmentation.

nDCG is safe, because it normalises by an ideal DCG computed over the same
judgement. Chunk-level recall is not, so :func:`unit_recall_at_k` answers the
question actually being asked --- *did the retriever surface the theorem* --- by
counting a unit as recalled when any retrieved chunk overlaps it. That is
invariant to fragmentation. Both are computed; the chunk-level one is reported
beside it with the confound named, never alone.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field

from linalg_rag.types import Chunk, FrozenModel

__all__ = [
    "ExcludedItem",
    "JudgedUnit",
    "RelevanceError",
    "RelevanceJudgements",
    "RetrievalSummary",
    "load_relevance",
    "project_to_chunks",
    "relevant_units_in",
    "summarise_retrieval",
    "unit_recall_at_k",
]

#: The only provenance this loader accepts. A judgement set produced some other
#: way would mean something else, and the metric that reads it could not tell.
AUTHOR_CITATIONS = "author_citations"


class RelevanceError(ValueError):
    """The judgement file could not be read as one."""


class JudgedUnit(FrozenModel):
    """One unit a solution's author said it uses.

    ``label`` and ``name`` are carried so the judgement is auditable without
    re-deriving it --- a reader can see *why* this unit is relevant. Neither is
    corpus text: the label is a handle and the name comes from the source's own
    index, the same names `eval_sets/syllabus/checklist.yaml` already versions.
    """

    unit_id: str
    label: str
    name: str


class ExcludedItem(FrozenModel):
    """An item with no judgement, and which of the three reasons applies.

    Reported rather than dropped, and never scored: none of the reasons is
    evidence that nothing is relevant. A solution can use a theorem without
    citing it, so this records a gap in what the author wrote down, not a gap in
    the corpus.
    """

    reason: str
    labels: tuple[str, ...] = ()


class RelevanceJudgements(FrozenModel):
    """Everything a retrieval run needs to know about what counts as relevant."""

    version: int = Field(ge=1)
    source_document: str
    provenance: str
    judgements: Mapping[str, tuple[JudgedUnit, ...]]
    excluded: Mapping[str, ExcludedItem] = Field(default_factory=dict)
    source_sha256: str | None = None

    def judged_items(self) -> tuple[str, ...]:
        return tuple(sorted(self.judgements))

    def units_for(self, item_id: str) -> tuple[str, ...]:
        return tuple(unit.unit_id for unit in self.judgements.get(item_id, ()))


def load_relevance(path: str | Path) -> RelevanceJudgements:
    """Read the judgement file, refusing what would silently mean something else.

    Two refusals. An unrecognised ``provenance``, because a set built another way
    answers a different question and nothing downstream could tell. And an item
    that is both judged and excluded, which would make every count depend on
    which branch a reader took first.
    """
    location = Path(path)
    if not location.is_file():
        raise RelevanceError(f"no relevance judgements at {location}")
    try:
        payload: Any = yaml.safe_load(location.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise RelevanceError(f"{location} is not valid YAML: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise RelevanceError(f"{location} should hold a mapping")

    try:
        judgements = RelevanceJudgements.model_validate(payload)
    except Exception as exc:
        raise RelevanceError(f"{location} is not a judgement set: {exc}") from exc

    if judgements.provenance != AUTHOR_CITATIONS:
        raise RelevanceError(
            f"{location} declares provenance {judgements.provenance!r}; this loader "
            f"reads {AUTHOR_CITATIONS!r} only. A set built another way measures "
            "something else, and no figure computed from it would say so."
        )
    both = sorted(set(judgements.judgements) & set(judgements.excluded))
    if both:
        raise RelevanceError(
            f"{location}: {len(both)} item(s) are both judged and excluded "
            f"({', '.join(both[:5])}). Every count would then depend on which list "
            "a reader consulted first."
        )
    return judgements


def relevant_units_in(chunk: Chunk, unit_ids: Sequence[str]) -> dict[str, float]:
    """How much of each relevant unit this chunk holds: 1.0 whole, else the share.

    Reads the boundary accounting the chunker already recorded rather than
    recomputing an overlap, so a judgement and the RQ1 severance figures cannot
    disagree about the same cut.
    """
    wanted = set(unit_ids)
    held: dict[str, float] = {}
    for contained in chunk.contained_units:
        if contained.unit_id in wanted:
            held[contained.unit_id] = 1.0
    for severed in chunk.severed_units:
        if severed.unit_id in wanted:
            held[severed.unit_id] = max(held.get(severed.unit_id, 0.0), severed.retained_fraction)
    return held


def project_to_chunks(unit_ids: Sequence[str], chunks: Sequence[Chunk]) -> dict[str, float]:
    """``chunk_id -> grade`` for one arm's chunks, for the metrics to consume.

    A chunk that holds several relevant units takes the **largest** share rather
    than their sum: a grade is how relevant one chunk is, and summing would let a
    chunk straddling three theorems outrank one containing a whole theorem
    without holding any of them usefully.

    Chunks with no relevant content are absent rather than present with 0.0. The
    metrics treat a zero grade and a missing key identically, and a mapping that
    listed every chunk would be a mapping nobody could read.
    """
    grades: dict[str, float] = {}
    for chunk in chunks:
        held = relevant_units_in(chunk, unit_ids)
        if held:
            grades[chunk.chunk_id] = max(held.values())
    return grades


def unit_recall_at_k(
    retrieved: Sequence[str],
    unit_ids: Sequence[str],
    chunks: Sequence[Chunk],
    k: int,
) -> float | None:
    """Share of relevant **units** surfaced by the top ``k`` chunks.

    A unit counts as recalled when any retrieved chunk overlaps it at all,
    however little. That is the fragmentation-invariant reading: the same unit
    split across four chunks is still one unit either way, so this number can be
    compared between chunking arms and `recall_at_k` cannot.

    ``None`` when the item has no relevant unit --- recall is undefined there,
    and 0.0 would be a fabricated measurement (D7).
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if len(set(retrieved)) != len(retrieved):
        raise ValueError("retrieved list contains duplicate ids; ranking is ill-defined")
    if not unit_ids:
        return None

    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    surfaced: set[str] = set()
    for chunk_id in list(retrieved)[:k]:
        chunk = by_id.get(chunk_id)
        if chunk is not None:
            surfaced |= set(relevant_units_in(chunk, unit_ids))
    return len(surfaced) / len(set(unit_ids))


class RetrievalSummary(FrozenModel):
    """Retrieval figures for one arm, with the excluded subset beside them.

    Modelled on `aggregation.StratumSummary`, which is this repository's settled
    answer to "a rate whose denominator is not the whole set": the excluded count
    travels with the rate, and the key names say which denominator they used.
    A caller who reads ``mean_ndcg_over_judged`` cannot mistake it for a mean over
    every item, which is what ``mean_ndcg`` would have invited.

    **Two recalls, and the order matters.** ``mean_unit_recall_over_judged`` is
    the one to read: it counts relevant *units* surfaced and does not move when
    fragmentation does. ``mean_chunk_recall_over_judged`` is reported beside it
    because it is what the standard metric computes, and it falls as chunk size
    falls for a reason that has nothing to do with retrieval --- measured on this
    corpus at 6.8, 10.0 and 16.8 relevant chunks per item for chunk sizes 1000,
    512 and 256, against 3.3 relevant units throughout. Reporting it alone would
    make fragmentation look like a chunking finding.

    ``k`` is on the summary rather than assumed, because every figure here is a
    figure at one cut-off and a table that lost it would be unreadable.
    """

    k: int = Field(ge=1)
    n_items: int = Field(ge=0)
    n_judged: int = Field(ge=0)
    n_excluded_no_judgement: int = Field(ge=0)
    excluded_by_reason: Mapping[str, int] = Field(default_factory=dict)
    mean_unit_recall_over_judged: float | None = None
    #: Share of judged items where the top ``k`` surfaced **at least one**
    #: relevant unit. Reported beside the recall and never instead of it,
    #: because the two answer different questions: this corpus judges 3.35
    #: relevant units per item on average (median 3, up to 16), so an item
    #: handed one of its three units scores 0.33 on recall and 1 here. Recall
    #: says how much of what an item needed arrived; this says whether anything
    #: useful arrived at all, and a reader given only one of them will
    #: mis-picture the retriever either way.
    unit_hit_rate_over_judged: float | None = None
    mean_chunk_recall_over_judged: float | None = None
    mean_ndcg_over_judged: float | None = None
    mean_precision_over_judged: float | None = None
    #: How many judged items each mean actually averaged. A metric returns
    #: ``None`` per item when it is undefined there (D7), so these can differ
    #: from ``n_judged`` and from each other, and a mean whose count nobody
    #: recorded is a mean nobody can weigh.
    n_scored_by_metric: Mapping[str, int] = Field(default_factory=dict)

    @property
    def excluded_rate(self) -> float | None:
        if self.n_items == 0:
            return None
        return self.n_excluded_no_judgement / self.n_items


def _mean(values: Sequence[float | None]) -> tuple[float | None, int]:
    """Mean over the defined values, with how many there were.

    ``None`` is dropped, never coerced: D7 makes an undefined metric ``None``
    precisely so it cannot be averaged as zero, and `ResultsWriter.write_csv`
    writes it as an empty cell for the same reason. Returning the count with the
    mean is what stops the drop from being invisible.
    """
    defined = [value for value in values if value is not None]
    if not defined:
        return None, 0
    return sum(defined) / len(defined), len(defined)


def summarise_retrieval(
    per_item: Mapping[str, Mapping[str, float | None]],
    judgements: RelevanceJudgements,
    *,
    k: int,
) -> RetrievalSummary:
    """Average the per-item figures over the judged items only.

    ``per_item`` maps ``item_id`` to that item's metrics --- keys
    ``unit_recall``, ``chunk_recall``, ``ndcg``, ``precision``, any of them
    ``None`` where undefined.

    An item that appears in ``judgements.excluded`` is refused rather than
    averaged. That is the whole point: `precision_at_k` returns ``0.0`` for an
    item with no relevant document, so twenty-five unjudged items dragged into a
    mean would look like a property of the retriever and be a property of the
    author's citation habits.
    """
    intruders = sorted(set(per_item) & set(judgements.excluded))
    if intruders:
        raise RelevanceError(
            f"{len(intruders)} item(s) with no judgement were scored: "
            f"{', '.join(intruders[:5])}. They must be dropped before scoring --- "
            "precision_at_k returns 0.0 for them, and a mean over those measures "
            "the author's citations rather than the retriever."
        )

    scored: dict[str, int] = {}
    means: dict[str, float | None] = {}
    for metric in ("unit_recall", "chunk_recall", "ndcg", "precision"):
        mean, count = _mean([values.get(metric) for values in per_item.values()])
        means[metric] = mean
        scored[metric] = count

    # Derived from the per-item recall rather than recomputed from the rankings:
    # a unit recall above zero *is* "at least one relevant unit surfaced", and a
    # second traversal could drift from the first. An item whose recall is
    # undefined (no relevant unit, D7) is undefined here too --- it is dropped
    # from the denominator instead of counting as a miss, which would report the
    # author's citation habits as a retrieval failure.
    hits = [
        None if value is None else float(value > 0.0)
        for value in (values.get("unit_recall") for values in per_item.values())
    ]
    hit_rate, hit_count = _mean(hits)
    scored["unit_hit"] = hit_count

    reasons: dict[str, int] = {}
    for item in judgements.excluded.values():
        reasons[item.reason] = reasons.get(item.reason, 0) + 1

    return RetrievalSummary(
        k=k,
        n_items=len(judgements.judgements) + len(judgements.excluded),
        n_judged=len(per_item),
        n_excluded_no_judgement=len(judgements.excluded),
        excluded_by_reason=dict(sorted(reasons.items())),
        mean_unit_recall_over_judged=means["unit_recall"],
        unit_hit_rate_over_judged=hit_rate,
        mean_chunk_recall_over_judged=means["chunk_recall"],
        mean_ndcg_over_judged=means["ndcg"],
        mean_precision_over_judged=means["precision"],
        n_scored_by_metric=dict(sorted(scored.items())),
    )
