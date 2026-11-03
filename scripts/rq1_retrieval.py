"""RQ1's retrieval half, run and scored --- with every rate beside its ceiling.

python scripts/rq1_retrieval.py --sizes 256 512 1024

**Why this exists at all.** Until 2026-08-30 nothing in the repository ran a
chunker. The registry could build one, `experiments/rq1_chunking/config.yaml`
declared one, and the pipeline had never executed --- so the first real run was
an ad-hoc script, and the defect it exposed (D45 applied after chunking, which
removed 64% to 91% of chunks depending on the size) had gone unnoticed because
nothing had ever looked.

**Every rate is printed beside its ceiling, and that is the point.** The run that
prompted this reported a unit recall of 0.089, which looked like a statement
about the retriever and was a statement about the filter: the ceiling was 0.718,
and 37 of 287 judged items could not have scored above zero. A rate without its
ceiling is not interpretable, so this script refuses to print one alone.

**No figure from here is reportable without its caveats.** The judgements are the
book author's citations (D55) --- a proxy for relevance, not relevance --- and
the 25 unjudged items are excluded from the sample rather than scored, because
`precision_at_k` divides by k and would give each of them 0.0.

**The chunker comes from the config, not from this file.** One arm per config
(`config.yaml`, `unit_atomic.yaml`, `unit_couples.yaml`), so a result is
attributable to a versioned file rather than to a flag someone typed.

**Both books are indexed, and the breakdown is per document.** The exercise book
carries every judgement; the theory book carries none and enters as distractors.
It is indexed anyway because it is the only place `unit_couples` differs from
`unit_atomic` at all --- all 141 of the exercise book's couples end in a
`worked_solution`, which D45 removes before chunking, so on that book alone the
two arms are identical by construction and a comparison run over it would print
two equal columns that read as a null result rather than as a rule that never
fired.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple, Protocol, cast

_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import yaml  # noqa: E402

from linalg_rag.chunking import couple_spans, indexable_regions  # noqa: E402
from linalg_rag.config import (  # noqa: E402
    LEXICAL_RETRIEVER_KINDS,
    ComponentConfig,
    ExperimentConfig,
    load_experiment_config,
)
from linalg_rag.evaluation.relevance import (  # noqa: E402
    RelevanceJudgements,
    RetrievalSummary,
    load_relevance,
    project_to_chunks,
    summarise_retrieval,
    unit_recall_at_k,
)
from linalg_rag.evaluation.retrieval_metrics import evaluate_ranking  # noqa: E402
from linalg_rag.ingestion.latex import NAMED_ROLE_MAPS, LatexExtractor  # noqa: E402
from linalg_rag.manifest import (  # noqa: E402
    MANIFEST_FILENAME,
    GitState,
    ResultsWriter,
    build_run_manifest,
    capture_git_state,
)
from linalg_rag.models.registry import build_component  # noqa: E402
from linalg_rag.protocols import ChunkingOutput, IndexReport  # noqa: E402
from linalg_rag.retrieval.context_headers import (  # noqa: E402
    embedded_texts,
    headings_for_chunks,
)
from linalg_rag.retrieval.index_policy import indexable_chunks  # noqa: E402
from linalg_rag.seeding import SeedState  # noqa: E402
from linalg_rag.types import (  # noqa: E402
    Chunk,
    ComponentProvenance,
    ExtractedUnit,
    SourceDocument,
)

#: The two GAL books, each with the role map its markup needs. `proof` is a
#: WORKED_SOLUTION in the exercise book (D19) and a PROOF in the theory book, and
#: nothing else distinguishes the two extractions.
BOOKS: tuple[tuple[str, str, str], ...] = (
    ("gal_libro_esercizi_2011", "LibroEse2011_ISBNCorretto_VF.tex", "exercise_book"),
    ("gal_teoria_2002", "algebra-lineare-2ndEditionVF.tex", "default"),
)


def ceiling(units: tuple[str, ...], chunks: tuple[Chunk, ...]) -> float | None:
    """The best unit recall this index could give, ignoring ``k`` and the model.

    Computed and printed for every arm because the alternative is what happened:
    a rate read as a property of the retriever when it was a property of what the
    index was allowed to hold. ``None`` where the item has no judgement, per D7.
    """
    if not units:
        return None
    wanted = set(units)
    reachable = {
        unit_id
        for chunk in chunks
        for unit_id in (
            {c.unit_id for c in chunk.contained_units} | {s.unit_id for s in chunk.severed_units}
        )
        if unit_id in wanted
    }
    return len(reachable) / len(wanted)


class Corpus(NamedTuple):
    """One book, extracted once and reused across every arm and every size."""

    document: SourceDocument
    text: str
    units: tuple[ExtractedUnit, ...]
    regions: tuple[tuple[int, int], ...]

    @property
    def indexable_characters(self) -> int:
        return sum(end - start for start, end in self.regions)


def read_books(data_dir: Path) -> list[Corpus]:
    """Extract both GAL books, or fail naming the one that is missing."""
    corpora: list[Corpus] = []
    for document_id, filename, role_map_name in BOOKS:
        source = data_dir / "raw" / filename
        if not source.is_file():
            raise FileNotFoundError(f"no corpus at {source}")
        document = SourceDocument(
            document_id=document_id,
            relative_path=f"raw/{filename}",
            sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        )
        extracted = LatexExtractor(
            encoding="iso-8859-1", role_map=NAMED_ROLE_MAPS[role_map_name]
        ).extract(document, source)
        units = tuple(extracted.units)
        corpora.append(
            Corpus(
                document=document,
                text=extracted.text,
                units=units,
                regions=indexable_regions(units, len(extracted.text)),
            )
        )
    return corpora


class SweepableChunker(Protocol):
    """What this script needs of a chunker, so the sweep's names are checked.

    `chunker_for` used to return `Any`, which switched off type checking on every
    attribute read from it --- including the parameter names the sweep rewrites,
    which is where two defects lived. The optional members are the ones only some
    arms declare; a missing one is `None`, never absent, so a caller cannot
    mistake "this arm has no ceiling" for "this attribute was misspelt".
    """

    strategy_name: str
    overlap: int
    chunk_size: int | None
    max_characters: int | None
    couple_ceiling: int | None

    def chunk(
        self,
        document: SourceDocument,
        text: str,
        units: Sequence[ExtractedUnit],
        *,
        regions: Sequence[tuple[int, int]] | None = None,
    ) -> ChunkingOutput: ...


def chunker_for(config: ExperimentConfig, size: int | None) -> SweepableChunker:
    """The arm's chunker: the config's own parameters, or the sweep's.

    ``size`` of ``None`` means **build exactly what the config declares**, which
    is what "one file per arm, so a result is attributable to a file" already
    promises. It is not a convenience: the sweep overrides `overlap` as well as
    the budget, so an arm whose whole point is a different overlap --- the
    no-overlap control --- would be silently rebuilt as the baseline it is meant
    to be compared against, the run would look successful, and the comparison
    would be between one arm and itself.

    When a size *is* given the override is by parameter name rather than
    positionally, and it fails loudly on an unknown chunker: silently sweeping
    nothing would produce three identical rows labelled with three different
    sizes.
    """
    assert config.chunker is not None
    params = dict(config.chunker.params)
    if size is not None:
        for name in ("chunk_size", "max_characters"):
            if name in params:
                budget = int(params[name])
                params[name] = size
                # EVERY parameter expressed relative to the budget moves with it,
                # or the arm is not the same arm across the sweep. `overlap` was
                # already rescaled; `couple_ceiling` was not, and that was a
                # defect with two faces: above 2,000 the constructor refused a
                # ceiling below the budget and the sweep died, and below it the
                # rule's reach moved silently --- 7.8x the budget at 256, 2x at
                # 1,024. Ratios are taken from the config, so the file still says
                # what the arm is and the sweep only says how big.
                for relative in ("overlap", "couple_ceiling", "overflow_allowance"):
                    if params.get(relative) is not None:
                        params[relative] = round(int(params[relative]) * size / budget)
                break
        else:
            raise ValueError(
                f"chunker {config.chunker.kind!r} declares neither chunk_size nor "
                "max_characters, so --sizes cannot sweep it"
            )
    built = build_component("chunker", ComponentConfig(kind=config.chunker.kind, params=params))
    assert built is not None
    return cast("SweepableChunker", built)


def couples_severed(corpus: Corpus, chunks: Sequence[Chunk]) -> tuple[int, int]:
    """How many of this book's indexable couples no single chunk holds whole.

    Counted only over couples lying inside an indexable region: a couple whose
    consequent D45 removed cannot be preserved by any strategy, and counting it
    would charge every arm for a decision none of them made.
    """
    mine = [c for c in chunks if c.document_id == corpus.document.document_id]
    couples = [
        couple
        for couple in couple_spans(corpus.units)
        if any(a <= couple.char_start and couple.char_end <= b for a, b in corpus.regions)
    ]
    severed = sum(
        not any(c.char_start <= couple.char_start and couple.char_end <= c.char_end for c in mine)
        for couple in couples
    )
    return severed, len(couples)


def shown(value: float | None) -> str:
    """A metric, or the word for its absence. Never ``0.0000`` (D7)."""
    return f"{value:.4f}" if value is not None else "undefined"


def rank_all_items(
    retriever: Any,
    judgements: RelevanceJudgements,
    problems: Path,
    kept: Sequence[Chunk],
    *,
    widest: int,
    limit: int | None,
    formulation: str,
    topics: Mapping[str, str],
    reformulations: Mapping[str, str] | None = None,
) -> tuple[dict[str, list[str]], dict[str, tuple[str, ...]], float | None]:
    """Retrieve once per judged item, at the widest cut-off, plus the ceiling.

    Narrower cut-offs are read off the prefix by the caller: the index ranks by
    ``(-score, chunk_id)``, so the top-k of a ranking is exactly the first k of
    its top-K for any K >= k. Re-querying per cut-off would compute the same list
    several times and invite the two to disagree.
    """
    rankings: dict[str, list[str]] = {}
    relevance: dict[str, tuple[str, ...]] = {}
    ceilings: list[float] = []
    for item_id in judgements.judged_items()[:limit]:
        problem = problems / f"{item_id}.tex"
        if not problem.is_file():
            continue
        query = build_query(
            problem.read_text(encoding="utf-8"),
            topics.get(item_id),
            formulation=formulation,
            reformulation=(reformulations or {}).get(item_id),
        )
        rankings[item_id] = list(retriever.retrieve(query, widest).chunk_ids())
        relevance[item_id] = judgements.units_for(item_id)
        top = ceiling(relevance[item_id], tuple(kept))
        if top is not None:
            ceilings.append(top)
    return rankings, relevance, (statistics.mean(ceilings) if ceilings else None)


def score_cut_off(
    k: int,
    rankings: Mapping[str, Sequence[str]],
    relevance: Mapping[str, tuple[str, ...]],
    kept: Sequence[Chunk],
    judgements: RelevanceJudgements,
) -> tuple[RetrievalSummary, float | None]:
    """One cut-off's figures, and the mean text volume they were computed on.

    The volume is the figure the whole ``k`` sweep exists for. At a fixed cut-off
    the amount of text handed to the reader scales with the chunk budget, so an
    arm with shorter chunks is scored on less material and its lower recall is
    partly a volume difference wearing the shape of a chunking finding. Recall
    against characters retrieved is what makes the arms comparable at all.
    """
    by_id = {chunk.chunk_id: chunk for chunk in kept}
    per_item: dict[str, dict[str, float | None]] = {}
    characters: list[int] = []
    for item_id, ranking_ids in rankings.items():
        retrieved = list(ranking_ids)[:k]
        relevant = relevance[item_id]
        ranking = evaluate_ranking(retrieved, project_to_chunks(relevant, kept), k)
        per_item[item_id] = {
            "unit_recall": unit_recall_at_k(retrieved, relevant, kept, k),
            "chunk_recall": ranking.recall,
            "ndcg": ranking.ndcg,
            "precision": ranking.precision,
        }
        characters.append(sum(by_id[chunk_id].n_characters for chunk_id in retrieved))
    return (
        summarise_retrieval(per_item, judgements, k=k),
        statistics.mean(characters) if characters else None,
    )


def per_document_facts(corpora: Sequence[Corpus], kept: Sequence[Chunk]) -> dict[str, object]:
    """Chunk counts and couple preservation, per book.

    Per document because the two books declare very different amounts of
    structure, and a corpus-level average over these two sources would be an
    exercise-book average wearing a corpus label.
    """
    facts: dict[str, object] = {}
    for corpus in corpora:
        document_id = corpus.document.document_id
        mine = [c for c in kept if c.document_id == document_id]
        severed, total = couples_severed(corpus, kept)
        facts[f"couples_preserved:{document_id}"] = (
            f"{total - severed}/{total}" if total else "no indexable couple"
        )
        facts[f"chunks:{document_id}"] = len(mine)
    return facts


class Arm(NamedTuple):
    """One built arm: what the config says to run, and what it takes to run it."""

    config: ExperimentConfig
    #: ``None`` for a lexical arm: BM25 indexes terms, and loading an encoder it
    #: never calls would put a model in the manifest that produced no vector.
    embedder: Any
    git_state: GitState


#: How the query is built from an item, as a **declared** parameter.
#:
#: It was inline and undeclared: the problem statement, squeezed and cut at 1,500
#: characters, because that is the obvious thing to write. Nobody chose it, and
#: it entered the first measurement as a default rather than as a decision ---
#: which is exactly what `DECISIONS.md` (open-questions index, §2) records, and
#: why no absolute RQ1 figure was reportable: the number moves with the
#: formulation and the formulation was written nowhere.
#:
#: Two formulations, and they measure different things:
#:
#: * `statement` --- the problem as the book states it. Retrieval **cold**, with
#:   no system around it. The lexical overlap is thin by construction: the
#:   statement is dominated by the specific matrix while the result to retrieve
#:   speaks in general. **This is the one RQ1 reports** (D79): RQ1 measures the
#:   chunking, so the query is the nuisance parameter and the defensible value
#:   is the one that adds nothing to the item's own text.
#: * `statement_and_topic` --- the statement plus the item's `topic`. Kept and
#:   runnable, as RQ1's **declared sensitivity condition**: it raises every arm
#:   by about a quarter without changing the ordering, which is what says the
#:   conclusion is not a property of the query.
#:
#: **Two more were considered and are refused in code**, so nobody adds them by
#: reflex: a query the agent formulates is what RQ2 measures, and using it here
#: would fuse two research questions; expansion with syllabus terms risks
#: injecting the answer into the question.
QUERY_FORMULATIONS: Mapping[str, str] = {
    "statement": "the problem statement as the book writes it",
    "statement_and_topic": "the statement, prefixed by the item's declared topic",
}

#: Runnable, and **never a scored figure**: these answer a question about the
#: measurement rather than about the retriever (D79).
#:
#: `statement_and_topic` moves two things at once, and its gain does not say
#: which one worked: the topic is general linear-algebra vocabulary the
#: statement lacks, *and* it is the chapter the item sits in --- while the
#: judged units are theory recalls of that same chapter of that same book. So
#: the label is also a five-bin locality hint read off the gold document.
#:
#: The permuted arm separates them by giving each item a **wrong but plausible**
#: chapter label. If the gain survives, the topic was supplying vocabulary; if
#: it collapses, the topic was selecting a chapter and the condition is an
#: oracle. Either way the question is closed by a measurement instead of an
#: argument, which is the only reason to run it.
DIAGNOSTIC_FORMULATIONS: Mapping[str, str] = {
    "statement_and_permuted_topic": (
        "DIAGNOSTIC ONLY --- the statement prefixed by ANOTHER item's topic, to "
        "separate vocabulary from chapter locality"
    ),
    # D99's control, built on the same question as the topic's. A reformulated
    # query that names common concepts --- rank, determinant, linear systems ---
    # could raise the hit rate on ANY item, because those concepts are judged
    # relevant to a great many of them. Handing each item another item's
    # reformulation separates the two readings: if the gain survives, it was
    # popularity; if it collapses, the query was describing its own exercise.
    "permuted_reformulated": (
        "DIAGNOSTIC ONLY --- ANOTHER item's reformulated query, to separate a "
        "query about this exercise from a query about common concepts (D99)"
    ),
}

#: The formulations that read `--reformulations`, scorable or not.
NEEDS_REFORMULATIONS = frozenset(
    {"reformulated", "statement_and_reformulated", "permuted_reformulated"}
)

#: Every name `--query` accepts. `QUERY_FORMULATIONS` stays the scorable set:
#: what a run may report is a smaller question than what it may execute, and
#: keeping the two sets apart is what stops a diagnostic from becoming a figure.
#: Retrieval v2 only (D99), and never RQ1's: RQ1 refused model-written queries
#: for the two reasons recorded above `QUERY_FORMULATIONS`, and those reasons
#: still hold *for RQ1*. In v2 the reformulation is one fixed call per item
#: before retrieval --- no loop, no decision whether to search --- so it is a
#: baseline for RQ2 rather than RQ2, and its prompt forbids solving the
#: exercise. They need `--reformulations`, read from a manifested run of
#: `scripts/reformulate_queries.py`, and `make_tables.py` never tables them:
#: it keeps the reported formulation alone.
REFORMULATED_FORMULATIONS: Mapping[str, str] = {
    "reformulated": "the generator's search query for the item, alone (D99)",
    "statement_and_reformulated": ("the generator's search query, prefixed to the statement (D99)"),
}

ALL_FORMULATIONS: Mapping[str, str] = {
    **QUERY_FORMULATIONS,
    **DIAGNOSTIC_FORMULATIONS,
    **REFORMULATED_FORMULATIONS,
}

#: The permutation's seed, declared for the same reason as the formulation: an
#: undeclared one makes the control unrepeatable, and a control nobody can
#: repeat proves nothing.
PERMUTED_TOPIC_SEED = 20260908

#: Where the statement is cut. Declared for the same reason as the formulation:
#: it bounds what the embedder sees, and bge-m3 reads 8,192 tokens, so this is a
#: choice about the query and not a limit of the model.
QUERY_CHARACTERS = 1500


def read_topics(items: Path) -> dict[str, str]:
    """Each item's declared topic, for the formulations that use it.

    Read from `items.yaml` rather than inferred: deriving one from the statement
    would put a guess inside the query and report it as retrieval.

    **What it is, exactly**, because "curated" overstates it and the overstatement
    is what D79 had to correct: the topic is `topic_at(chapters, char_start)` in
    `scripts/build_gal_evalset.py` --- the slug of the exercise book chapter the
    item *falls in*, assigned by character offset. Five values over 312 items. It
    is a fact about the item's position in the gold document, not a reading of
    what the item is about, and the judged units live in that same chapter.
    """
    if not items.is_file():
        return {}
    raw = yaml.safe_load(items.read_text(encoding="utf-8"))
    entries = raw.get("items", []) if isinstance(raw, dict) else []
    return {
        str(entry["item_id"]): str(entry["topic"])
        for entry in entries
        if isinstance(entry, dict) and entry.get("item_id") and entry.get("topic")
    }


def permute_topics(topics: Mapping[str, str], *, seed: int = PERMUTED_TOPIC_SEED) -> dict[str, str]:
    """Each item's topic replaced by a **different** one, deterministically.

    Wrong by construction rather than wrong by luck: with five labels and 118 of
    287 items in one of them, a plain shuffle leaves a large minority holding
    their own topic, and the control would then measure a mixture. Drawing from
    the other labels guarantees every item is mislabelled, which is the
    condition the question needs.

    It does not preserve the label distribution --- the draw is uniform over the
    other four, the real one is not --- and that is a declared property of the
    control, not an oversight: what is being asked is whether a *plausible wrong*
    chapter still helps, and every item must be wrong for the answer to mean
    anything.
    """
    rng = random.Random(seed)
    labels = sorted(set(topics.values()))
    if len(labels) < 2:
        return dict(topics)
    return {
        item_id: rng.choice([label for label in labels if label != topic])
        for item_id, topic in sorted(topics.items())
    }


def permute_reformulations(
    reformulations: Mapping[str, str], *, seed: int = PERMUTED_TOPIC_SEED
) -> dict[str, str]:
    """Each item handed **another** item's reformulation, deterministically.

    A derangement, not a shuffle: a plain shuffle leaves some items holding their
    own query, and the control would measure a mixture of the two conditions.
    Built as a seeded shuffle followed by a one-step rotation, which moves every
    item by construction. Items from the same chapter can still receive each
    other's queries, which makes the control *conservative* --- a same-chapter
    query is closer than a random one --- and is stated rather than filtered.
    """
    order = sorted(reformulations)
    if len(order) < 2:
        return dict(reformulations)
    random.Random(seed).shuffle(order)
    return {
        order[index]: reformulations[order[(index + 1) % len(order)]] for index in range(len(order))
    }


def build_query(
    text: str,
    topic: str | None,
    *,
    formulation: str,
    reformulation: str | None = None,
) -> str:
    """One query, built the way the run declared.

    The topic is *prefixed*: it is the general vocabulary the statement lacks,
    and putting it after 1,500 characters of matrix entries would leave it
    outside the window on the longest items --- the ones that need it most.

    The permuted formulation shares this path on purpose. It differs from
    `statement_and_topic` in the topic it is *handed* and in nothing else, so the
    two runs cannot drift apart in the assembly and be compared anyway.
    """
    squeezed = " ".join(text.split())[:QUERY_CHARACTERS]
    if formulation == "statement":
        return squeezed
    if formulation in NEEDS_REFORMULATIONS:
        if not reformulation:
            # Refused, never fallen back to the statement: a silent fallback
            # would score an item under one condition while its row names
            # another, and the difference is the whole measurement.
            raise ValueError(f"formulation {formulation!r} needs a reformulation for this item")
        if formulation in ("reformulated", "permuted_reformulated"):
            return reformulation
        return f"{reformulation}. {squeezed}"
    if formulation in ("statement_and_topic", "statement_and_permuted_topic"):
        return f"{topic.replace('_', ' ')}. {squeezed}" if topic else squeezed
    raise ValueError(f"no query formulation named {formulation!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("experiments/rq1_chunking/config.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--judgements", type=Path, default=Path("eval_sets/gal/relevance.yaml"))
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=None,
        help=(
            "budgets to sweep, one index build each. OMIT to run the chunker "
            "exactly as the config declares it --- the sweep overrides overlap "
            "as well as the budget, so an arm that declares its own overlap must "
            "not be swept."
        ),
    )
    parser.add_argument(
        "--ks",
        type=int,
        nargs="+",
        default=[5],
        help=(
            "cut-offs to score, all from one index build. Sweeping k is how the "
            "arms are compared at matched RETRIEVED VOLUME rather than at matched "
            "nominal budget: at a fixed k an arm with shorter chunks is scored on "
            "less text, and its lower recall is partly that difference."
        ),
    )
    parser.add_argument(
        "--query",
        choices=sorted(ALL_FORMULATIONS),
        nargs="+",
        default=["statement"],
        help=(
            "how the query is built from an item (D79); recorded in the run. "
            "`statement` is what RQ1 reports; `statement_and_topic` is its "
            "sensitivity condition; the permuted one is diagnostic and never a figure"
        ),
    )
    parser.add_argument(
        "--reformulations",
        type=Path,
        default=None,
        help=(
            "reformulations.jsonl from a manifested run of scripts/reformulate_queries.py; "
            "required by the `reformulated` formulations (D99)"
        ),
    )
    parser.add_argument("--limit", type=int, default=None, help="score only the first N items")
    parser.add_argument("--output-root", type=Path, default=Path("results"))
    parser.add_argument(
        "--family",
        default="rq1",
        help=(
            "the directory under --output-root that holds this family's runs. "
            "`rq1` is RQ1's closed comparison; `retrieval_v2` is the programme "
            "that tries to raise the level (D97), and it writes elsewhere so a "
            "table built from RQ1's root cannot pick up one of its arms."
        ),
    )
    return parser


def prepare_arm(config_path: Path) -> Arm | str:
    """The arm, or the sentence saying why there is nothing to run.

    Everything refusable is refused **here, before the first index build**, which
    is a quarter hour of CPU. The dirty-worktree check earned that position by
    costing one: it used to run inside `build_run_manifest` at the very end, so a
    dirty tree threw away work that had already been done.

    The git state is captured once and carried, rather than checked here and
    captured later: two captures could disagree, and the manifest would then name
    a commit the run did not use.
    """
    config = load_experiment_config(config_path)
    if config.chunker is None:
        return f"{config_path} configures no chunker"
    if config.retriever is None:
        return f"{config_path} configures no retriever; there is nothing to run."
    embedder = build_component("embedding_model", config.embedding_model)
    if embedder is None and config.retriever.kind not in LEXICAL_RETRIEVER_KINDS:
        return f"{config_path} configures no embedding_model; a dense retriever cannot run."
    git_state = capture_git_state()
    if git_state.dirty and not config.allow_dirty_worktree:
        listed = "\n  ".join(git_state.dirty_paths[:20])
        return (
            "refusing to start: the working tree is dirty, so a result could not be "
            f"re-derived from a commit.\n  {listed}\n"
            "Commit the changes, or set allow_dirty_worktree: true in the config to "
            "record the run as non-reproducible."
        )
    return Arm(config=config, embedder=embedder, git_state=git_state)


class BuiltIndex(NamedTuple):
    """One budget's index and the facts a row needs about how it was made.

    ``size`` and ``overlap`` are what the chunker **actually** carries, not what
    was asked for: with no sweep they come from the config, and a row saying
    `null` would make the arm unplottable against the swept ones.
    """

    retriever: Any
    chunks: Sequence[Chunk]
    report: IndexReport
    components: list[ComponentProvenance]
    size: int
    strategy: str
    overlap: int
    context_headers: bool = False


def index_for(arm: Arm, corpora: Sequence[Corpus], swept_size: int | None) -> BuiltIndex:
    """Chunk both books at one budget and build the index over the result.

    The retriever's `context_headers` parameter --- declared in the config, so
    the hash and the manifest carry it --- says whether the embedded string
    carries the heading a chunk begins under. It is applied here because the
    units live here and an index does not hold them; the chunk itself is never
    modified, and the flag travels into the row because an index built on
    augmented text is a different index.
    """
    chunker = chunker_for(arm.config, swept_size)
    size = getattr(chunker, "chunk_size", None) or chunker.max_characters
    assert size is not None  # every chunker declares one or the other

    outputs = [
        chunker.chunk(corpus.document, corpus.text, corpus.units, regions=corpus.regions)
        for corpus in corpora
    ]
    chunks = tuple(chunk for output in outputs for chunk in output.chunks)
    # The chunker is RQ1's independent variable, and it was the one component the
    # manifest did not record: `IndexReport.provenance` carries the embedder's
    # model and revision, so that half was covered, and the config snapshot
    # carries the declared parameters --- but `components` is the field that says
    # what was actually built.
    components = [outputs[0].provenance]

    kept, exclusion = indexable_chunks(chunks)
    # Zero is the expected reading: the exclusion happened before chunking, so
    # this backstop should find nothing. A non-zero count means a caller chunked
    # the whole stream, and every figure below would be capped.
    if exclusion.n_excluded:
        print(
            f"  WARNING: {exclusion.n_excluded} chunks dropped by D45 at size {size}; "
            "the exclusion did not happen before chunking and these rates are capped",
            file=sys.stderr,
        )

    retriever = build_component("retriever", arm.config.retriever, embedding_model=arm.embedder)
    assert retriever is not None  # guarded in `prepare_arm`
    context_headers = bool(getattr(retriever, "context_headers", False))
    text_for = None
    if context_headers:
        units = [unit for corpus in corpora for unit in corpus.units]
        text_for = embedded_texts(kept, headings_for_chunks(kept, units))
    report = retriever.build_index(kept, text_for=text_for)
    components.append(report.provenance)
    return BuiltIndex(
        retriever=retriever,
        chunks=kept,
        report=report,
        components=components,
        size=size,
        strategy=chunker.strategy_name,
        overlap=chunker.overlap,
        context_headers=context_headers,
    )


def report_header(
    arm: Arm,
    corpora: Sequence[Corpus],
    built: BuiltIndex,
    per_document: Mapping[str, object],
    *,
    mean_ceiling: float | None,
) -> None:
    """Everything printed once per budget, before the per-cut-off table.

    Per document, because the two books declare very different amounts of
    structure and a corpus-level average over these two sources would be an
    exercise-book average wearing a corpus label.
    """
    kept = built.chunks
    lengths = [c.n_characters for c in kept]
    print(f"\n=== {arm.config.experiment_id} size={built.size} overlap={built.overlap} ===")
    print(
        f"  {built.report.chunks_indexed} chunks indexed, "
        f"effective length median {statistics.median(lengths):.0f} "
        f"(nominal {built.size}), {built.report.build_seconds:.0f}s to build"
    )
    for corpus in corpora:
        document_id = corpus.document.document_id
        mine = [c for c in kept if c.document_id == document_id]
        print(
            f"  {document_id:<24}: {len(mine):>5} chunks, "
            f"median {statistics.median([c.n_characters for c in mine]):.0f}, "
            f"couples kept whole {per_document[f'couples_preserved:{document_id}']}"
        )
    print(f"  ceiling on unit recall  : {mean_ceiling:.3f}" if mean_ceiling else "  ceiling: n/a")
    print(
        f"  {'k':>4} {'chars@k':>9} {'unit rec.':>10} {'chunk rec.':>11} {'nDCG':>7} {'prec.':>7}"
    )


def result_row(
    arm: Arm,
    built: BuiltIndex,
    summary: RetrievalSummary,
    per_document: Mapping[str, object],
    *,
    k: int,
    mean_characters: float | None,
    mean_ceiling: float | None,
) -> dict[str, object]:
    """One row of the arm's results: the figures and everything needed to read them.

    The embedder travels with every row so a table generator can refuse the
    scripted stub, whose vectors encode no semantics and whose retrieval figures
    are not reportable under any caveat. The budget, the overlap and the
    retrieved volume travel too, because the arms are comparable at equal volume
    and not at equal `k`.
    """
    lengths = [c.n_characters for c in built.chunks]
    retriever_kind = arm.config.retriever.kind if arm.config.retriever is not None else "unknown"
    return {
        "experiment_id": arm.config.experiment_id,
        # A lexical arm has no encoder, and the field says so rather than being
        # left null: `null` reads as "not recorded", and this is recorded ---
        # there was none.
        "embedding_model": (
            arm.embedder.model_id if arm.embedder is not None else f"none ({retriever_kind})"
        ),
        "embedding_revision": (arm.embedder.model_version if arm.embedder is not None else None),
        # The retriever is a swept parameter from D97 on, so it is a column and
        # not a caption: two rows differing in it are not repeats.
        "retriever_kind": retriever_kind,
        # Asked of the loaded model, not read from the config, where it is
        # normally null. Vectors differ between CPU and GPU under one config
        # hash --- environment facts are deliberately outside the hash --- so a
        # table that mixes hardware across arms would be comparing two things.
        "embedding_device": getattr(arm.embedder, "resolved_device", None),
        "strategy": built.strategy,
        "size": built.size,
        "overlap": built.overlap,
        # Not a property of the chunker: the chunks are identical either way and
        # only the embedded string differs. It is a column because two rows that
        # differ in it are not repeats.
        "context_headers": built.context_headers,
        "k": k,
        "chunks_indexed": built.report.chunks_indexed,
        "median_characters": statistics.median(lengths) if lengths else None,
        "mean_retrieved_characters": mean_characters,
        "build_seconds": built.report.build_seconds,
        "ceiling_unit_recall": mean_ceiling,
        "unit_recall": summary.mean_unit_recall_over_judged,
        "unit_hit_rate": summary.unit_hit_rate_over_judged,
        "chunk_recall": summary.mean_chunk_recall_over_judged,
        "ndcg": summary.mean_ndcg_over_judged,
        "precision": summary.mean_precision_over_judged,
        "n_judged": summary.n_judged,
        "n_excluded_no_judgement": summary.n_excluded_no_judgement,
        **per_document,
    }


def write_run(
    arm: Arm,
    rows: Sequence[Mapping[str, object]],
    components: Sequence[ComponentProvenance],
    *,
    output_root: Path,
    family: str,
    sizes: Sequence[int] | None,
    ks: Sequence[int],
    judgements: Path,
    formulation: Sequence[str],
) -> Path:
    """A manifested run directory, not a bare JSON file.

    The repository convention is that every run records its git commit, config
    hash, model versions and seeds, and this script wrote none of it --- so every
    RQ1 figure produced before that was fixed is untraceable to the code that
    made it. `ResultsWriter` refuses to hand out a path until the manifest is on
    disk, which is what makes the convention hold rather than merely be stated.

    The budget and the cut-offs are in the filename, not only in the rows: each
    index build is minutes of CPU, so a sweep is normally run one budget at a
    time, and a name carrying only the experiment id would let the second
    invocation silently overwrite the first.
    """
    # With no sweep the budget comes from the first row, so the name still says
    # which one produced the file.
    swept_values: list[object] = list(sizes) if sizes else [rows[0]["size"] if rows else "config"]
    swept = "-".join(str(value) for value in swept_values)
    swept += ".k" + "-".join(str(k) for k in sorted(ks))
    swept += ".q-" + "+".join(formulation)
    manifest = build_run_manifest(
        arm.config,
        SeedState(
            seed=arm.config.seed,
            caveats=(
                "retrieval is deterministic: the index is exhaustive and ties break "
                "on (-score, chunk_id), so the seed governs nothing here",
            ),
        ),
        components=list(components),
        git_state=arm.git_state,
        notes=(
            f"cut-offs {sorted(ks)}; "
            f"budgets {sizes if sizes else 'from the config'}; "
            f"judgements {judgements}; "
            f"embedding device {getattr(arm.embedder, 'resolved_device', 'unrecorded')}; "
            # In the manifest and in the filename both: two runs of one arm can
            # now differ in the query alone, and a figure whose formulation is
            # not recorded is the state DECISIONS.md (open-questions index, §2) describes.
            + "; ".join(f"query {name} ({ALL_FORMULATIONS[name]})" for name in formulation)
            + (
                "; DIAGNOSTIC ROWS PRESENT --- rows carrying diagnostic_only are not "
                "results about the retriever (D79)"
                if any(name in DIAGNOSTIC_FORMULATIONS for name in formulation)
                else ""
            )
        ),
    )
    run_dir: Path = output_root / family / arm.config.experiment_id / manifest.run_id
    with ResultsWriter(run_dir, manifest) as writer:
        destination: Path = writer.path(f"retrieval.{swept}.json")
        destination.write_text(
            json.dumps(list(rows), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return run_dir


def score_one_budget(
    arm: Arm,
    corpora: Sequence[Any],
    built: Any,
    judgements: Any,
    problems: Path,
    topics: Mapping[str, str],
    args: argparse.Namespace,
) -> list[dict[str, object]]:
    """One index build, ranked once and scored at every cut-off.

    Its own function because `main` is the place a script grows without anyone
    deciding to grow it, and this loop is the part that changes whenever a
    parameter is added --- the query formulation was the latest.
    """
    kept = built.chunks
    per_document = per_document_facts(corpora, kept)
    rows: list[dict[str, object]] = []
    for formulation in args.query:
        rows.extend(
            _score_one_formulation(
                arm,
                corpora,
                built,
                judgements,
                problems,
                topics,
                args,
                formulation=formulation,
                per_document=per_document,
            )
        )
    return rows


def _score_one_formulation(
    arm: Arm,
    corpora: Sequence[Any],
    built: Any,
    judgements: Any,
    problems: Path,
    topics: Mapping[str, str],
    args: argparse.Namespace,
    *,
    formulation: str,
    per_document: Any,
) -> list[dict[str, object]]:
    """One formulation, scored against an index that is **not** rebuilt for it.

    The index is the expensive half --- minutes of GPU, a quarter hour of CPU ---
    and it does not depend on the query. Re-invoking the script per formulation
    used to rebuild it each time, which is how a three-condition table costs
    three times what it needs to; worse, three builds are three chances for the
    arms being compared to differ by something other than the query.
    """
    kept = built.chunks
    rankings, relevance, mean_ceiling = rank_all_items(
        built.retriever,
        judgements,
        problems,
        kept,
        widest=max(args.ks),
        limit=args.limit,
        formulation=formulation,
        topics=permute_topics(topics) if formulation in DIAGNOSTIC_FORMULATIONS else topics,
        reformulations=(
            permute_reformulations(args.reformulation_map)
            if formulation == "permuted_reformulated" and args.reformulation_map
            else getattr(args, "reformulation_map", None)
        ),
    )
    report_header(arm, corpora, built, per_document, mean_ceiling=mean_ceiling)
    print(f"  query: {formulation}", file=sys.stderr)

    rows: list[dict[str, object]] = []
    for k in sorted(args.ks):
        summary, mean_characters = score_cut_off(k, rankings, relevance, kept, judgements)
        rows.append(
            result_row(
                arm,
                built,
                summary,
                per_document,
                k=k,
                mean_characters=mean_characters,
                mean_ceiling=mean_ceiling,
            )
            | {
                "query_formulation": formulation,
                # In every row, not only in the manifest: a row is what
                # `make_tables.py` reads, and a diagnostic that travels without
                # its label is a diagnostic that ends up in a table (D79).
                "diagnostic_only": formulation in DIAGNOSTIC_FORMULATIONS,
            }
        )
        print(
            f"  {k:>4} {mean_characters or 0:>9.0f} "
            f"{shown(summary.mean_unit_recall_over_judged):>10} "
            f"{shown(summary.mean_chunk_recall_over_judged):>11} "
            f"{shown(summary.mean_ndcg_over_judged):>7} "
            f"{shown(summary.mean_precision_over_judged):>7}"
        )
    if rows:
        last = rows[-1]
        print(f"  scored {last['n_judged']}, excluded {last['n_excluded_no_judgement']}")
    return rows


def attach_reformulations(args: argparse.Namespace) -> str | None:
    """Load ``--reformulations`` onto ``args``, or the sentence refusing to run.

    Refused **before** the first index build, which is minutes of GPU: a
    reformulated formulation with no file, a file outside a manifested run
    directory, and a file missing a query for any judged item. The last one
    matters most --- scoring 280 items under a condition and 287 under the
    statement would make the two rows differ in their denominator as well as in
    the query.
    """
    wanted = [name for name in args.query if name in NEEDS_REFORMULATIONS]
    if not wanted:
        args.reformulation_map = None
        return None
    path = args.reformulations
    if path is None or not path.is_file():
        return f"{', '.join(wanted)} need --reformulations, and {path} is not a file"
    if not (path.parent / MANIFEST_FILENAME).is_file():
        return f"{path} is not in a manifested run directory; its provenance is unknown"
    found: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            if record.get("query"):
                found[str(record["item_id"])] = str(record["query"])
    judged = load_relevance(args.judgements).judged_items()[: args.limit]
    missing = [item for item in judged if item not in found]
    if missing:
        return (
            f"{len(missing)} judged item(s) have no reformulation in {path} "
            f"({', '.join(missing[:5])}); resume scripts/reformulate_queries.py first"
        )
    args.reformulation_map = found
    return None


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    refused = attach_reformulations(args)
    if refused:
        print(refused, file=sys.stderr)
        return 2

    try:
        corpora = read_books(args.data_dir)
    except FileNotFoundError as missing:
        print(missing, file=sys.stderr)
        return 2

    prepared = prepare_arm(args.config)
    if isinstance(prepared, str):
        print(prepared, file=sys.stderr)
        return 2
    arm = prepared

    assert arm.config.chunker is not None  # guarded in `prepare_arm`
    print(f"arm: {arm.config.experiment_id} ({arm.config.chunker.kind})", file=sys.stderr)
    if arm.embedder is None:
        print("embedder: none (lexical retriever)", file=sys.stderr)
    else:
        print(f"embedder: {arm.embedder.model_id} @ {arm.embedder.model_version}", file=sys.stderr)
    for corpus in corpora:
        print(
            f"  {corpus.document.document_id}: {len(corpus.regions)} indexable regions, "
            f"{corpus.indexable_characters} characters",
            file=sys.stderr,
        )

    judgements = load_relevance(args.judgements)
    problems = args.judgements.parent / "problems"
    topics = read_topics(args.judgements.parent / "items.yaml")
    for formulation in args.query:
        print(f"query: {formulation} --- {ALL_FORMULATIONS[formulation]}", file=sys.stderr)
        if formulation in DIAGNOSTIC_FORMULATIONS:
            print(
                f"  topics permuted with seed {PERMUTED_TOPIC_SEED}; every item is "
                "deliberately mislabelled. THIS IS A CONTROL: its figures answer "
                "whether the topic supplies vocabulary or chapter locality, and "
                "are not results about the retriever.",
                file=sys.stderr,
            )
    rows: list[dict[str, object]] = []
    components: list[ComponentProvenance] = []

    for swept_size in args.sizes or [None]:
        built = index_for(arm, corpora, swept_size)
        components.extend(built.components)
        rows.extend(score_one_budget(arm, corpora, built, judgements, problems, topics, args))

    run_dir = write_run(
        arm,
        rows,
        components,
        output_root=args.output_root,
        family=args.family,
        sizes=args.sizes,
        ks=args.ks,
        judgements=args.judgements,
        formulation=args.query,
    )
    print(f"\nwrote {run_dir}", file=sys.stderr)
    print(
        "\nThese are scores against the AUTHOR'S CITATIONS (D55), not against relevance. "
        "A result used without being labelled is absent from the judgements.",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
