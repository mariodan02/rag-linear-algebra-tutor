"""Did the items whose retrieval worked answer better? (D101)

    python scripts/rq1_downstream_conditional.py \\
        --config experiments/rq1_downstream/config.yaml \\
        --run results/rq1_downstream/rq1_downstream_baseline_fixed/6be96f3113c9

**The question D100 could not ask.** With the reformulated query the retriever
puts a relevant unit in front of the model for four items in five, and
downstream correctness does not move --- not against the statement query and not
against retrieving nothing (D99, D100). Those are cell means: they compare an
arm with an arm. They cannot say whether, *inside* a cell, the items whose
retrieval surfaced the right unit were answered better than the items it missed.
If they were, the context helps when it arrives and the cell mean is diluted by
the misses; if they were not, the model is not using what it is given, and the
whole retrieval stage is decoration.

**Everything here is a join over runs that already happened.** No GPU, no new
generation: the per-item outcomes live in the run's checkpoint (D64), the
retrieved chunk ids in `retrieval_context.json`, and the chunks are rebuilt from
the arm's own config --- chunking is deterministic and needs no embedder, so the
same chunk ids come back.

**This is a mechanism analysis, and it does not restate D100's criterion.** That
criterion was declared before the run and is answered: no arm beat its
references. What follows is conditional on an outcome nobody chose in advance,
so it is read as a diagnosis of *why*, never as a second verdict --- the
difference this repository has had to learn twice (D81, D95).

**A hit is the retrieval half's own definition**, reused rather than
re-implemented: an item is a hit when a retrieved chunk overlaps a unit the
book's author cited for it (`relevant_units_in`, D55). So the 25 items with no
judgement are outside this analysis, not silently counted as misses.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, NamedTuple

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

import rq1_downstream  # noqa: E402
import rq1_retrieval as rq1  # noqa: E402

from linalg_rag.config import load_experiment_config  # noqa: E402
from linalg_rag.evaluation.relevance import load_relevance, relevant_units_in  # noqa: E402
from linalg_rag.manifest import (  # noqa: E402
    ResultsWriter,
    build_run_manifest,
    capture_git_state,
)
from linalg_rag.retrieval.index_policy import indexable_chunks  # noqa: E402
from linalg_rag.seeding import SeedState  # noqa: E402
from linalg_rag.types import Chunk  # noqa: E402

STRATA = ("fully_verifiable", "partially_verifiable", "not_verifiable")
INSTRUMENTS = ("cas", "llm_judge")


def rebuild_chunks(config_path: Path, size: int, data_dir: Path) -> dict[str, Chunk]:
    """The arm's indexable chunks, by id, rebuilt from its config.

    Deterministic and embedder-free: the ids in `retrieval_context.json` are
    these ids, and the script refuses below if they are not --- a rebuild that
    silently produced different chunks would answer the question about another
    index.
    """
    config = load_experiment_config(config_path)
    chunker = rq1.chunker_for(config, size)
    chunks = [
        chunk
        for corpus in rq1.read_books(data_dir)
        for chunk in chunker.chunk(
            corpus.document, corpus.text, corpus.units, regions=corpus.regions
        ).chunks
    ]
    kept, _ = indexable_chunks(tuple(chunks))
    return {chunk.chunk_id: chunk for chunk in kept}


def hits_by_item(
    retrieval: list[dict[str, Any]],
    chunks: dict[str, Chunk],
    judgements: Any,
) -> dict[str, bool]:
    """``item_id -> did a retrieved chunk overlap a relevant unit``.

    Judged items only. The overlap test is `relevant_units_in`, the same one
    `unit_recall_at_k` uses, so "hit" here means exactly what the retrieval
    half's hit rate means (D96).
    """
    judged = set(judgements.judged_items())
    found: dict[str, bool] = {}
    for record in retrieval:
        item_id = str(record["item_id"])
        if item_id not in judged:
            continue
        units = judgements.units_for(item_id)
        found[item_id] = any(
            relevant_units_in(chunks[chunk_id], units)
            for chunk_id in record["chunk_ids"]
            if chunk_id in chunks
        )
    return found


def outcomes_by_item(checkpoint: Path) -> dict[tuple[str, str], bool | None]:
    """``(item_id, instrument) -> correct``, from the run's own checkpoint (D64).

    ``None`` where the instrument did not decide: the CAS abstains on most items
    and a rate is taken over what was decided, here as everywhere (D2).
    """
    outcomes: dict[tuple[str, str], bool | None] = {}
    for line in checkpoint.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        for record in payload.get("records", ()):
            key = (str(record["item_id"]), str(record["instrument"]))
            outcomes[key] = record["correct"]
    return outcomes


def control_outcomes(path: Path) -> dict[tuple[str, str], bool | None]:
    """The no-retrieval arm's per-item outcomes, from RQ3's GAL run (D83).

    **The confound this file exists for.** An item whose retrieval hits may
    simply be a more standard exercise --- one whose vocabulary matches the book
    because the exercise is typical --- and a typical exercise is also easier to
    solve without any book at all. Splitting the CONTROL by the same hit labels
    measures that: if the control shows the same gap, the gap is item difficulty
    and not retrieved context.
    """
    outcomes: dict[tuple[str, str], bool | None] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            raw = (row.get("correct") or "").strip().lower()
            correct = None if raw == "" else raw in ("true", "1", "yes")
            outcomes[(str(row["item_id"]), str(row["instrument"]))] = correct
    return outcomes


def _rate(correct: int, decided: int) -> tuple[float | None, float | None]:
    if not decided:
        return None, None
    accuracy = correct / decided
    return accuracy, math.sqrt(accuracy * (1 - accuracy) / decided)


def _show(correct: int, decided: int) -> str:
    accuracy, error = _rate(correct, decided)
    if accuracy is None or error is None:
        return "     ---   "
    return f"{accuracy:.3f} +-{error:.3f} ({correct}/{decided})"


def tabulate(
    hits: dict[str, bool],
    outcomes: dict[tuple[str, str], bool | None],
    strata: dict[str, str],
) -> dict[tuple[str, str, bool], Counter[str]]:
    """``(stratum, instrument, hit) -> counts of correct/incorrect/undecided``."""
    counts: dict[tuple[str, str, bool], Counter[str]] = {}
    for stratum in STRATA:
        for instrument in INSTRUMENTS:
            for hit in (True, False):
                counts[(stratum, instrument, hit)] = Counter()
    for item_id, hit in hits.items():
        found = strata.get(item_id)
        if found is None:
            continue
        for instrument in INSTRUMENTS:
            correct = outcomes.get((item_id, instrument))
            key = (found, instrument, hit)
            if key not in counts:
                continue
            if correct is None:
                counts[key]["undecided"] += 1
            else:
                counts[key]["correct" if correct else "incorrect"] += 1
    return counts


def report(counts: dict[tuple[str, str, bool], Counter[str]], header: str) -> None:
    print(f"\n{header}\n")
    for stratum in STRATA:
        for instrument in INSTRUMENTS:
            counts_here = {hit: counts[(stratum, instrument, hit)] for hit in (True, False)}
            decided = {
                hit: counts_here[hit]["correct"] + counts_here[hit]["incorrect"]
                for hit in (True, False)
            }
            if not decided[True] and not decided[False]:
                continue
            print(f"=== {stratum} / {instrument} ===")
            for hit, label in ((True, "unita' arrivata"), (False, "unita' mancata ")):
                print(
                    f"  {label}  {_show(counts_here[hit]['correct'], decided[hit])}"
                    f"  {counts_here[hit]['undecided']} indecisi"
                )
            first, error_first = _rate(counts_here[True]["correct"], decided[True])
            second, error_second = _rate(counts_here[False]["correct"], decided[False])
            if first is not None and second is not None and error_first and error_second:
                difference = first - second
                sigma = math.sqrt(error_first**2 + error_second**2)
                print(
                    f"  differenza {difference:+.3f}, {abs(difference) / sigma:.1f} errori "
                    "standard combinati"
                )
            print()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, required=True, action="append", help="the arm's config; repeatable"
    )
    parser.add_argument(
        "--run",
        type=Path,
        required=True,
        action="append",
        help="a downstream run directory, paired with the --config before it",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--items", type=Path, default=Path("eval_sets/gal/items.yaml"))
    parser.add_argument("--judgements", type=Path, default=Path("eval_sets/gal/relevance.yaml"))
    parser.add_argument(
        "--write",
        action="store_true",
        help="also write the counts under --output-root, for scripts/make_tables.py",
    )
    parser.add_argument("--output-root", type=Path, default=Path("results"))
    parser.add_argument(
        "--control",
        type=Path,
        default=None,
        help=(
            "correctness_gal.csv from the no-retrieval run (D83). Splitting IT by the "
            "same hit labels says whether the hit items are simply the easier ones"
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="per-item outcomes; derived from the run's own scope when omitted",
    )
    parser.add_argument(
        "--rejudged",
        action="store_true",
        help=(
            "read each derived checkpoint's rejudged sibling, written by "
            "scripts/rejudge.py (D136); refuses an arm that has none"
        ),
    )
    return parser


def rejudged_name(name: str) -> str:
    """`.checkpoint-<hash>.<rest>` -> `.checkpoint-<hash>.rejudged.<rest>`, as
    `scripts/rejudge.py` names what it writes (D136)."""
    prefix, _, after = name.partition("-")
    digest, _, rest = after.partition(".")
    return f"{prefix}-{digest}.rejudged.{rest}"


class ArmJoin(NamedTuple):
    """One arm's join, kept whole so it can be written as well as printed."""

    arm: str
    run_id: str
    scope: dict[str, Any]
    judged: int
    hits: int
    counts: dict[tuple[str, str, bool], Counter[str]]
    control: dict[tuple[str, str, bool], Counter[str]] | None


def one_arm(config_path: Path, run: Path, args: argparse.Namespace) -> ArmJoin | None:
    """One arm's cross-tabulation, or ``None`` after saying why it cannot be made."""
    scope = json.loads((run / "correctness_downstream.json").read_text(encoding="utf-8"))
    retrieval = json.loads((run / "retrieval_context.json").read_text(encoding="utf-8"))
    config = load_experiment_config(config_path)
    if str(scope["arm"]) != config.experiment_id:
        print(
            f"{run} is arm {scope['arm']}, {config_path} is {config.experiment_id}: "
            "the chunks would be rebuilt from the wrong config",
            file=sys.stderr,
        )
        return None

    checkpoint = args.checkpoint or rq1_downstream.checkpoint_path(
        run.parent.parent.parent,
        config.experiment_id,
        config.config_hash(),
        size=int(scope["size"]),
        k=int(scope["k"]),
        context_characters=int(scope["context_characters"]),
        query=str(scope.get("query_formulation", "statement")),
    )
    if args.rejudged and args.checkpoint is None:
        checkpoint = checkpoint.with_name(rejudged_name(checkpoint.name))
    if not checkpoint.is_file():
        print(f"no per-item outcomes at {checkpoint}", file=sys.stderr)
        return None

    chunks = rebuild_chunks(config_path, int(scope["size"]), args.data_dir)
    retrieved = {chunk_id for record in retrieval for chunk_id in record["chunk_ids"]}
    unknown = retrieved - set(chunks)
    if unknown:
        print(
            f"{len(unknown)} retrieved chunk id(s) are absent from the rebuilt index "
            f"({', '.join(sorted(unknown)[:3])}): the rebuild does not reproduce the run's "
            "chunking, so the join would describe another index",
            file=sys.stderr,
        )
        return None

    judgements = load_relevance(args.judgements)
    strata = {
        str(row["item_id"]): str(row["stratum"])
        for line in checkpoint.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for row in (json.loads(line)["result"],)
    }
    hits = hits_by_item(retrieval, chunks, judgements)
    control = None
    if args.control is not None:
        control = tabulate(hits, control_outcomes(args.control), strata)
        report(
            control,
            f"CONTROLLO SENZA RETRIEVAL, diviso con le stesse etichette di "
            f"{scope['arm']}: se il divario c'e' anche qui, e' difficolta' degli "
            "item e non contesto recuperato",
        )
    counts = tabulate(hits, outcomes_by_item(checkpoint), strata)
    report(
        counts,
        f"braccio {scope['arm']}; budget {scope['size']}, k={scope['k']}, "
        f"tetto {scope['context_characters']}, query "
        f"{scope.get('query_formulation', 'statement')} --- "
        f"{sum(hits.values())} item su {len(hits)} giudicati hanno ricevuto almeno "
        "un'unita' rilevante",
    )
    return ArmJoin(
        arm=str(scope["arm"]).removeprefix("rq1_downstream_"),
        run_id=run.name,
        scope={key: scope[key] for key in ("size", "k", "context_characters") if key in scope}
        | {"query_formulation": scope.get("query_formulation", "statement")},
        judged=len(hits),
        hits=sum(hits.values()),
        counts=counts,
        control=control,
    )


def _cells(counts: dict[tuple[str, str, bool], Counter[str]]) -> list[dict[str, Any]]:
    return [
        {
            "stratum": stratum,
            "instrument": instrument,
            "hit": hit,
            "correct": counter["correct"],
            "incorrect": counter["incorrect"],
            "undecided": counter["undecided"],
        }
        for (stratum, instrument, hit), counter in sorted(counts.items())
    ]


def write_results(joins: list[ArmJoin], configs: list[Path], args: argparse.Namespace) -> Path:
    """Counts only --- no item id, no text --- under a manifested run directory.

    Written so `make_tables.py` can table D101 instead of the chapter citing it
    in words: a figure that only a script's stdout ever held is a figure nobody
    can trace. The manifest is built from the first arm's config, which is the
    commit and environment the join ran under; the runs joined are named in it.
    """
    config = load_experiment_config(configs[0])
    manifest = build_run_manifest(
        config,
        SeedState(seed=config.seed, caveats=("a join over completed runs; nothing is sampled",)),
        components=[],
        git_state=capture_git_state(),
        notes=(
            "D101 within-cell join over downstream runs "
            + ", ".join(f"{join.arm}/{join.run_id}" for join in joins)
            + (f"; control {args.control}" if args.control else "")
        ),
    )
    run_dir: Path = Path(args.output_root) / "rq1_downstream_conditional" / manifest.run_id
    payload = {
        "arms": [
            {
                "arm": join.arm,
                "downstream_run": join.run_id,
                **join.scope,
                "judged_items": join.judged,
                "hit_items": join.hits,
                "cells": _cells(join.counts),
                "control_cells": _cells(join.control) if join.control is not None else None,
            }
            for join in joins
        ]
    }
    with ResultsWriter(run_dir, manifest) as writer:
        writer.write_json("conditional.json", payload)
    return run_dir


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if len(args.config) != len(args.run):
        print("--config and --run must come in pairs", file=sys.stderr)
        return 2
    pooled: dict[tuple[str, str, bool], Counter[str]] = {}
    joins: list[ArmJoin] = []
    for config_path, run in zip(args.config, args.run, strict=True):
        join = one_arm(config_path, run, args)
        if join is None:
            return 2
        joins.append(join)
        for key, counter in join.counts.items():
            pooled.setdefault(key, Counter()).update(counter)
    if len(args.run) > 1:
        report(
            pooled,
            f"TUTTI E {len(args.run)} I BRACCI SOMMATI --- attenzione: gli stessi item "
            "compaiono in ogni braccio, quindi questo non e' un campione "
            f"{len(args.run)} volte piu' grande e l'errore standard qui e' ottimista",
        )
    if args.write:
        print(f"wrote {write_results(joins, args.config, args)}", file=sys.stderr)
    print(
        "Analisi condizionata a un esito, non un secondo verdetto: il criterio di D100 "
        "e' stato dichiarato prima della corsa ed e' gia' risposto (D101).",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
