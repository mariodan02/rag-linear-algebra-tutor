"""RQ4's long-context arm: the corpus in the prompt, one arrangement per invocation.

    python scripts/rq4_long_context.py --config experiments/rq4_rag_vs_longcontext/config.yaml \\
        --position book_order --limit 3

**What it runs.** `LongContextSolutionGenerator` over the GAL set, with the two
books --- worked solutions removed as in the index (D45), theory first (D110) ---
placed before every problem, and scored by the same CAS and the same judge as
every other arm, per stratum and never aggregated (D1). The arrangement is a flag,
because the four of them share one config and differ in nothing the config names.

**Which items.** `book_order` scores every item. The three moved arrangements
score only the items D55 judges, because moving "the cited units" of an item that
cites none would silently be `book_order` under another name; the item count is
printed and recorded. Positions are compared on the judged items alone.

**The RAG arm and the control are not here** (D113). They are RQ5's Nemotron
arms, `experiments/rq5_open_vs_commercial/nemotron_{retrieval,no_retrieval}.yaml`,
which share this config's generator, prompt, judge and verifier and record the
same cost fields, run at the same commit as the four arrangements.

**Refused before the model is asked anything**: a config that declares a retriever,
a book order naming a book that was not extracted, and a corpus that together with
the output budget does not fit the declared window --- an inapplicable cell (D40),
reported as such rather than discovered as a truncation.

**No figure from a `--limit` run is reportable.** It exists to measure whether the
cluster holds a request this long, and what one item costs, before a full pass.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from linalg_rag.config import load_experiment_config  # noqa: E402
from linalg_rag.evaluation.aggregation import aggregate_correctness  # noqa: E402
from linalg_rag.evaluation.gal_evalset import load_gal_items  # noqa: E402
from linalg_rag.evaluation.gal_harness import evaluate_gal, summarise_gal  # noqa: E402
from linalg_rag.evaluation.relevance import load_relevance  # noqa: E402
from linalg_rag.generation.long_context import (  # noqa: E402
    BookText,
    CorpusContext,
    LongContextSolutionGenerator,
    Position,
)
from linalg_rag.manifest import ResultsWriter, build_run_manifest  # noqa: E402
from linalg_rag.safety import assert_not_versioned  # noqa: E402
from linalg_rag.seeding import SeedState  # noqa: E402

#: Tokens left for the system prompt and the problem statement, on top of the
#: corpus and the output budget. Solve prompt and the longest statement are a few
#: thousand tokens; this is a floor on the margin, not an estimate of it.
PROMPT_MARGIN_TOKENS = 8192


def _script(name: str) -> Any:
    """A sibling script, imported by path: `rq1_retrieval` for the extraction and
    D45's regions, `rq1_downstream` for building the generator, CAS and judge ---
    so no arm builds either a second way."""
    path = _ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("experiments/rq4_rag_vs_longcontext/config.yaml")
    )
    parser.add_argument(
        "--position", required=True, choices=[position.value for position in Position]
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--content-root", type=Path, default=Path("eval_sets/gal"))
    parser.add_argument("--limit", type=int, default=None, help="score only the first N items")
    parser.add_argument("--output-root", type=Path, default=Path("results"))
    return parser


def refuse_config(config: Any) -> str | None:
    """Everything refusable about the config before a tokenizer is loaded."""
    if config.retriever is not None or config.embedding_model is not None:
        return (
            "the long-context arm retrieves nothing, and this config declares a retriever or "
            "an encoder: the run would be filed as long context while carrying an index."
        )
    extras = config.extras
    for key in ("book_order", "tokenizer", "long_context_window_tokens", "gal_items"):
        if not extras.get(key):
            return f"extras.{key} is required by the long-context arm (D109, D110)"
    tokenizer = extras["tokenizer"]
    if not isinstance(tokenizer, Mapping) or set(tokenizer) != {"repo", "revision"}:
        return "extras.tokenizer must name exactly `repo` and `revision`"
    return None


def books_in_order(corpora: list[Any], order: list[str]) -> list[BookText] | str:
    """The extracted books as `BookText`, in the declared order, or why not."""
    by_id = {corpus.document.document_id: corpus for corpus in corpora}
    unknown = [document_id for document_id in order if document_id not in by_id]
    if unknown or len(order) != len(by_id):
        return f"extras.book_order {order} does not name the extracted books {sorted(by_id)}"
    return [
        BookText(
            document_id=document_id,
            text=by_id[document_id].text,
            regions=tuple(by_id[document_id].regions),
            units={
                unit.unit_id: (unit.char_start, unit.char_end) for unit in by_id[document_id].units
            },
        )
        for document_id in order
    ]


def build_corpus(books: list[BookText], tokenizer_spec: dict[str, str]) -> CorpusContext:
    """The book-order context, with token offsets under the generator's tokenizer."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_spec["repo"], revision=tokenizer_spec["revision"], local_files_only=True
    )
    draft = CorpusContext(books, token_starts=[])
    encoded = tokenizer(draft.text, add_special_tokens=False, return_offsets_mapping=True)
    return CorpusContext(books, token_starts=[start for start, _ in encoded["offset_mapping"]])


def refuse_window(config: Any, corpus: CorpusContext) -> str | None:
    """An inapplicable cell (D40): the corpus and the output do not fit the window."""
    window = int(config.extras["long_context_window_tokens"])
    output = int(config.agent.params.get("max_output_tokens", 0)) if config.agent else 0
    needed = corpus.tokens + output + PROMPT_MARGIN_TOKENS
    if needed > window:
        return (
            f"INAPPLICABLE (D40): the corpus is {corpus.tokens} tokens, the output budget "
            f"{output} and the prompt margin {PROMPT_MARGIN_TOKENS}, {needed} in all, against "
            f"a window of {window}. Recorded as inapplicable, not run and not truncated."
        )
    return None


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    position = Position(args.position)
    config = load_experiment_config(args.config)
    refusal = refuse_config(config)
    if refusal is not None:
        print(refusal, file=sys.stderr)
        return 2

    try:
        corpora = _script("rq1_retrieval").read_books(args.data_dir)
    except FileNotFoundError as missing:
        print(missing, file=sys.stderr)
        return 2
    books = books_in_order(corpora, list(config.extras["book_order"]))
    if isinstance(books, str):
        print(books, file=sys.stderr)
        return 2
    corpus = build_corpus(books, dict(config.extras["tokenizer"]))
    refusal = refuse_window(config, corpus)
    if refusal is not None:
        print(refusal, file=sys.stderr)
        return 2

    # The manifest is built before any model is asked, so a dirty tree is refused
    # while it is still free to refuse.
    build_run_manifest(config, SeedState(seed=config.seed))

    trio = _script("rq1_downstream").build_trio(config, args.config)
    if trio is None:
        return 2
    inner, verifier, validator = trio

    relevance = load_relevance(_ROOT / "eval_sets" / "gal" / "relevance.yaml")
    cited = {item_id: relevance.units_for(item_id) for item_id in relevance.judged_items()}
    items = list(load_gal_items(config.extras["gal_items"]))
    if position is not Position.BOOK_ORDER:
        items = [item for item in items if item.item_id in cited]
    if args.limit is not None:
        items = items[: args.limit]
        print(
            f"--limit {args.limit}: NO FIGURE FROM THIS RUN IS REPORTABLE. It measures whether "
            "the request fits and what an item costs.",
            file=sys.stderr,
        )

    generator = LongContextSolutionGenerator(
        generator=inner, corpus=corpus, position=position, cited=cited
    )
    print(
        f"long context: {corpus.tokens} corpus tokens, position {position.value}, "
        f"{len(items)} items",
        file=sys.stderr,
    )

    # Per item (D64). The name carries the position because it is a flag and not
    # in the config hash: four arrangements share one config, and a hash-only name
    # would let `relevant_middle` resume `book_order` and report one as the other.
    checkpoint = (
        args.output_root
        / "rq4_long_context"
        / config.experiment_id
        / f".checkpoint-{config.config_hash()[:16]}.{position.value}.jsonl"
    )
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    assert_not_versioned(checkpoint, reason="RQ4 long-context run checkpoint")

    evaluation = evaluate_gal(
        items,
        generator=generator,
        verifier=verifier,
        validator=validator,
        content_root=args.content_root,
        checkpoint=checkpoint,
    )

    run_dir = write_run(config, generator, evaluation, args=args, n_items=len(items))
    print(f"\nwrote {run_dir}", file=sys.stderr)
    return 0


def write_run(
    config: Any,
    generator: LongContextSolutionGenerator,
    evaluation: Any,
    *,
    args: argparse.Namespace,
    n_items: int,
) -> Path:
    """A manifested run directory with the three files the arm owes.

    The position rides in the scope and the notes because it is a flag, not
    config: a manifest without it could not tell two arrangements apart.
    """
    position = generator.position
    corpus_tokens = generator.corpus.tokens
    manifest = build_run_manifest(
        config,
        SeedState(
            seed=config.seed, caveats=("the arrangement is deterministic; generation is not",)
        ),
        components=[generator._provenance()],
        notes=f"RQ4 long-context arm; position {position.value}; {corpus_tokens} corpus tokens; "
        f"{n_items} items" + ("; LIMITED RUN, not reportable" if args.limit else ""),
    )
    run_dir: Path = args.output_root / "rq4_long_context" / config.experiment_id / manifest.run_id
    scope: dict[str, object] = {
        "arm": config.experiment_id,
        "position": position.value,
        "corpus_tokens": corpus_tokens,
        "items": n_items,
        "items_scope": "all" if position is Position.BOOK_ORDER else "judged (D55)",
    }
    with ResultsWriter(run_dir, manifest) as writer:
        writer.write_json(
            "summary_long_context.json", summarise_gal(list(evaluation.results)) | scope
        )
        writer.write_json(
            "correctness_long_context.json",
            scope
            | {
                "limited": args.limit is not None,
                "report": aggregate_correctness(list(evaluation.records)).as_rows()
                if evaluation.records
                else None,
                "reason": None if evaluation.records else "the evaluation set scored no items",
            },
        )
        # Unit ids, counts and offsets, never the text (rule 3).
        writer.write_json(
            "long_context_records.json",
            [json.loads(record.model_dump_json()) for record in generator.records],
        )
    return run_dir


if __name__ == "__main__":
    raise SystemExit(main())
