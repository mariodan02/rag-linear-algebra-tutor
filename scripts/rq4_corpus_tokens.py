#!/usr/bin/env python3
"""How many tokens the long-context arm of RQ4 would put in the prompt.

    python scripts/rq4_corpus_tokens.py --results-root results

**The question it answers.** RQ4 places the corpus in the context instead of
retrieving from it, and whether that is possible is a property of the pair of
corpus and model (D40). D40 could only state a range --- 267,000 to 356,000
tokens at three to four characters per token --- because the repository had no
tokenizer of a generating model to run. This counts with the generator's own.

**It counts the corpus the arm would actually receive, not the raw one.** The
long-context arm must exclude worked solutions for the same reason the index
does (D45): the exercise book is both the corpus and the source of the
evaluation items, and a prompt carrying the authored solution does not
distinguish solving the exercise from restating it. The 1,068,908 characters
D40 cites include those solutions. Both figures are written, side by side, so the
difference is measured rather than assumed.

**The excluded text is dropped the way the index drops it**: the spans
`indexable_regions` keeps, in book order, joined by a blank line. The separator
is a choice of this script and costs a handful of tokens per region; the
per-region count is written so the join can be checked.

**Tokenizer only, no weights, no GPU.** The tokenizer is read from the snapshot
the cluster serves (`hpc/*.sbatch`, `MODEL_REV`). Chat-template and system-prompt
tokens are not counted here: they belong to the prompt, not to the corpus.

**It also measures what D110 moves**: the units the book's author cites for each
item (D55's judgements), against the chapters that contain them. Two tables: one
row per chapter of the exercise book --- by ordinal, never by title --- and one
row per judged item, with the tokens of its cited units, the tokens of their
chapters, whether they sit in the item's own chapter, and where the first and
last of them fall, in tokens, inside the context, theory book first (D110).
That last pair is the position the relevant material already has in the
book-order condition, recorded so that condition carries positional information
too.

**No corpus text is written** --- counts only.
"""

from __future__ import annotations

import argparse
import bisect
import datetime as dt
import importlib.util
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from linalg_rag.config import canonical_hash  # noqa: E402
from linalg_rag.evaluation.gal_evalset import load_gal_items  # noqa: E402
from linalg_rag.evaluation.relevance import load_relevance  # noqa: E402
from linalg_rag.manifest import (  # noqa: E402
    MANIFEST_SCHEMA_VERSION,
    ResultsWriter,
    RunManifest,
    capture_environment,
    capture_git_state,
)
from linalg_rag.seeding import SeedState  # noqa: E402

EXPERIMENT_ID = "rq4_corpus_tokens"

#: The generator every RQ1 and RQ3 run on the cluster served, at the revision
#: `hpc/rq1_downstream.sbatch` pins. A count under another tokenizer is a count
#: about another model.
TOKENIZER = "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16"
REVISION = "2dc98e2afe4face0e4ce40972a915c45368bd34a"

#: How kept regions are joined. Declared, and recorded in the manifest.
SEPARATOR = "\n\n"

#: The book the judgements point into (D55), and the two curated files read.
EXERCISE_BOOK = "gal_libro_esercizi_2011"
#: The order the books stand in the context: theory, then exercises, as the
#: course teaches them (D110). Decides where "the middle" falls and every
#: offset `relevant_units.csv` records.
BOOK_ORDER = ("gal_teoria_2002", EXERCISE_BOOK)
RELEVANCE = _ROOT / "eval_sets" / "gal" / "relevance.yaml"
ITEMS = _ROOT / "eval_sets" / "gal" / "items.yaml"


def _rq1() -> Any:
    """`scripts/rq1_retrieval.py`, imported for `read_books`: the same extraction
    and the same exclusion regions the index is built from."""
    path = _ROOT / "scripts" / "rq1_retrieval.py"
    spec = importlib.util.spec_from_file_location("rq1_retrieval", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _tokens(tokenizer: Any, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def _tokenizer() -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TOKENIZER, revision=REVISION, local_files_only=True)


def measure(corpora: Sequence[Any], tokenizer: Any) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """One row per book and one total row; the input digests beside them."""

    rows: list[dict[str, Any]] = []
    digests: dict[str, str] = {}
    for corpus in corpora:
        digests[corpus.document.document_id] = corpus.document.sha256
        kept = [corpus.text[start:end] for start, end in corpus.regions]
        kept = [text for text in kept if text.strip()]
        joined = SEPARATOR.join(kept)
        full_tokens = _tokens(tokenizer, corpus.text)
        kept_tokens = _tokens(tokenizer, joined)
        rows.append(
            {
                "document_id": corpus.document.document_id,
                "characters_full": len(corpus.text),
                "tokens_full": full_tokens,
                "characters_without_solutions": len(joined),
                "tokens_without_solutions": kept_tokens,
                "regions_kept": len(kept),
                "tokens_regions_summed": sum(_tokens(tokenizer, text) for text in kept),
                "tokens_per_character_full": round(full_tokens / len(corpus.text), 4),
                "tokens_per_character_without_solutions": round(kept_tokens / len(joined), 4),
            }
        )
    total: dict[str, Any] = {"document_id": "TOTAL"}
    for key in (
        "characters_full",
        "tokens_full",
        "characters_without_solutions",
        "tokens_without_solutions",
        "regions_kept",
        "tokens_regions_summed",
    ):
        total[key] = sum(row[key] for row in rows)
    # The two books would be joined by one more separator in a real prompt;
    # counted as such rather than ignored.
    total["tokens_without_solutions"] += _tokens(tokenizer, SEPARATOR)
    total["tokens_per_character_full"] = round(total["tokens_full"] / total["characters_full"], 4)
    total["tokens_per_character_without_solutions"] = round(
        total["tokens_without_solutions"] / total["characters_without_solutions"], 4
    )
    rows.append(total)
    return rows, digests


def _slug(title: str) -> str:
    """A chapter title in the shape `EvaluationItem.topic` uses."""
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")


def _chapter(unit: Any) -> str | None:
    for flag in unit.flags:
        if flag.startswith("chapter:"):
            return str(flag.removeprefix("chapter:"))
    return None


def _kept_text(corpus: Any) -> str:
    """A book as the arm receives it: the regions D45 keeps, joined."""
    return SEPARATOR.join(
        corpus.text[start:end] for start, end in corpus.regions if corpus.text[start:end].strip()
    )


def measure_relevant(
    corpus: Any, tokenizer: Any, preceding: str = ""
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Chapter rows and per-item rows for the exercise book, as the arm receives it.

    Positions are token offsets into the context in book order (D110): the
    ``preceding`` text --- the theory book and a separator --- then the exercise
    book with worked solutions removed and regions joined as `measure` joins
    them. So an offset is where the cited material stands in the prompt's corpus,
    not merely inside its own book.
    """
    kept = [(start, end) for start, end in corpus.regions if corpus.text[start:end].strip()]
    pieces: list[str] = []
    origin: list[tuple[int, int, int]] = []  # (source start, source end, joined start)
    cursor = 0
    for start, end in kept:
        if pieces:
            cursor += len(SEPARATOR)
        origin.append((start, end, cursor))
        pieces.append(corpus.text[start:end])
        cursor += end - start
    joined = SEPARATOR.join(pieces)
    context = preceding + joined
    encoded = tokenizer(context, add_special_tokens=False, return_offsets_mapping=True)
    starts = [start for start, _ in encoded["offset_mapping"]]

    def joined_position(source: int) -> int:
        for start, end, at in origin:
            if source < end:
                return len(preceding) + at + max(0, source - start)
        return len(context)

    def token_offset(source: int) -> int:
        return bisect.bisect_left(starts, joined_position(source))

    def kept_tokens(lo: int, hi: int) -> int:
        return token_offset(hi) - token_offset(lo)

    units = {unit.unit_id: unit for unit in corpus.units}
    spans: dict[str, list[int]] = {}
    order: list[str] = []
    for unit in corpus.units:
        title = _chapter(unit)
        if title is None:
            continue
        if title not in spans:
            spans[title] = [unit.char_start, unit.char_end]
            order.append(title)
        spans[title][0] = min(spans[title][0], unit.char_start)
        spans[title][1] = max(spans[title][1], unit.char_end)
    chapter_tokens = {title: kept_tokens(*spans[title]) for title in order}
    chapter_rows = [
        {"chapter": index + 1, "tokens_without_solutions": chapter_tokens[title]}
        for index, title in enumerate(order)
    ]

    relevance = load_relevance(RELEVANCE)
    topics = {item.item_id: item.topic for item in load_gal_items(ITEMS)}
    item_rows: list[dict[str, Any]] = []
    for item_id in relevance.judged_items():
        cited = [units[unit_id] for unit_id in dict.fromkeys(relevance.units_for(item_id))]
        chapters = {_chapter(unit) for unit in cited}
        slugs = {_slug(title) for title in chapters if title}
        own = topics.get(item_id)
        where = "own" if slugs == {own} else ("partly_own" if own in slugs else "elsewhere")
        item_rows.append(
            {
                "item_id": item_id,
                "cited_units": len(cited),
                "chapters": len(chapters),
                "tokens_cited_units": sum(_tokens(tokenizer, unit.text) for unit in cited),
                "tokens_chapters": sum(chapter_tokens[title] for title in chapters if title),
                "cited_in_item_chapter": where,
                "first_cited_token_offset": min(token_offset(u.char_start) for u in cited),
                "last_cited_token_offset": max(token_offset(u.char_end) for u in cited),
            }
        )
    return chapter_rows, item_rows


def build_manifest(data_dir: Path, digests: dict[str, str]) -> RunManifest:
    config_snapshot: dict[str, Any] = {
        "data_dir": str(data_dir),
        "tokenizer": TOKENIZER,
        "tokenizer_revision": REVISION,
        "separator": json.dumps(SEPARATOR),
        "excluded_roles": "INDEX_EXCLUDED_ROLES (D45), via indexable_regions",
        "input_digests": digests,
        "book_order": list(BOOK_ORDER),
        "relevance": str(RELEVANCE.relative_to(_ROOT)),
        "items": str(ITEMS.relative_to(_ROOT)),
    }
    return RunManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        run_id=f"{EXPERIMENT_ID}-{canonical_hash(config_snapshot)[:12]}",
        created_at=dt.datetime.now(dt.UTC).isoformat(),
        experiment_id=EXPERIMENT_ID,
        research_question="rq4",
        config_hash=canonical_hash(config_snapshot),
        config_snapshot=config_snapshot,
        git=capture_git_state(),
        seeds=SeedState(
            seed=0,
            caveats=("deterministic count: nothing is sampled, so the seed governs nothing",),
        ),
        environment=capture_environment(),
        notes=(
            "token count of the corpus the RQ4 long-context arm would receive; "
            "prompt and chat-template tokens not included"
        ),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=_ROOT / "data")
    parser.add_argument("--results-root", type=Path, default=_ROOT / "results")
    args = parser.parse_args(argv)

    try:
        corpora = _rq1().read_books(args.data_dir)
    except FileNotFoundError as missing:
        print(missing, file=sys.stderr)
        return 2
    tokenizer = _tokenizer()
    rows, digests = measure(corpora, tokenizer)
    by_id = {corpus.document.document_id: corpus for corpus in corpora}
    preceding = "".join(_kept_text(by_id[book]) + SEPARATOR for book in BOOK_ORDER[:-1])
    chapter_rows, item_rows = measure_relevant(by_id[EXERCISE_BOOK], tokenizer, preceding)

    manifest = build_manifest(args.data_dir, digests)
    run_dir = args.results_root / EXPERIMENT_ID / manifest.run_id
    with ResultsWriter(run_dir, manifest) as writer:
        writer.write_csv("corpus_tokens.csv", rows, columns=list(rows[0].keys()))
        writer.write_csv("chapters.csv", chapter_rows, columns=list(chapter_rows[0].keys()))
        writer.write_csv("relevant_units.csv", item_rows, columns=list(item_rows[0].keys()))

    print(f"wrote {run_dir}", file=sys.stderr)
    for row in rows:
        print(
            f"{row['document_id']:26} full {row['characters_full']:>9,} char "
            f"{row['tokens_full']:>8,} tok | senza soluzioni "
            f"{row['characters_without_solutions']:>9,} char "
            f"{row['tokens_without_solutions']:>8,} tok"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
