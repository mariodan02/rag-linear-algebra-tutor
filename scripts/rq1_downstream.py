"""RQ1's downstream half: does the chunking that retrieves better also answer better? (D91)

    python scripts/rq1_downstream.py --config experiments/rq1_chunking/config.yaml \\
        --size 1024 --k 5 --limit 20

**Why this exists.** RQ1 asks whether structure-aware chunking beats fixed-size
*jointly on retrieval metrics and downstream answer correctness*. Until this
script, only the first half could be run: `rq1_retrieval.py` scores whether the
right unit was surfaced, and stops there. Nothing measured whether an arm's
context produces better solutions --- and the two can disagree. An arm can
surface the right theorem cut in half, which is the failure structure-awareness
exists to prevent and which recall cannot see.

**One arm per invocation, one index, one pass over the evaluation set.** The
index comes from the arm's own config, exactly as in the retrieval half and
through the same functions, so the two halves cannot drift into measuring two
different chunkers under one name.

**Retrieval is a fixed stage here, and that is the RQ1/RQ2 boundary.**
`RetrievingSolutionGenerator` retrieves once, before generation, with no decision
about whether to retrieve and no second look. The agentic version --- retrieval
as a tool the agent invokes --- is what RQ2 measures, and it needs this as its
control arm. Building it here would fuse the two questions.

**What is reported.** `CorrectnessRecord`s per (stratum, instrument), aggregated
by `aggregate_correctness` and **never across strata** (D1): a CAS certification
and a judge's opinion answer different questions, and averaging them reports a
reliability nobody measured. The GAL harness builds those records, so this script
reuses it rather than re-implementing the rule --- the same reason
`gal_harness.py` exists in the shape it does.

**No figure from a `--limit` run is reportable.** It exists so the chain can be
exercised end to end before spending a full pass on every item.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from linalg_rag.config import load_experiment_config  # noqa: E402
from linalg_rag.evaluation.aggregation import aggregate_correctness  # noqa: E402
from linalg_rag.evaluation.gal_evalset import load_gal_items  # noqa: E402
from linalg_rag.evaluation.gal_harness import evaluate_gal, summarise_gal  # noqa: E402
from linalg_rag.generation.retrieved import RetrievingSolutionGenerator  # noqa: E402
from linalg_rag.manifest import (  # noqa: E402
    MANIFEST_FILENAME,
    ResultsWriter,
    build_run_manifest,
)
from linalg_rag.models.registry import build_component  # noqa: E402
from linalg_rag.safety import assert_not_versioned  # noqa: E402
from linalg_rag.seeding import SeedState  # noqa: E402

#: How much retrieved text may reach the prompt, in characters. Declared for the
#: reason RQ1 declares every budget: without a ceiling an arm with larger chunks
#: hands the model more material at the same `k`, and could win on volume rather
#: than on where it cut --- the confound the retrieval half reports `chars@k` to
#: expose. Eight thousand is about eight chunks at the 1,024 budget.
CONTEXT_CHARACTERS = 8000


def _rq1() -> Any:
    """`scripts/rq1_retrieval.py`, imported for the index it knows how to build.

    By path rather than duplicated: building an arm's index involves the
    extractor, the role maps, D45's regions, the swept budget and the embedder,
    and a second copy of that would be a second chunker wearing the same name.
    """
    path = _ROOT / "scripts" / "rq1_retrieval.py"
    spec = importlib.util.spec_from_file_location("rq1_retrieval", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("experiments/rq1_chunking/config.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--items", type=Path, default=Path("eval_sets/gal/items.yaml"))
    parser.add_argument("--content-root", type=Path, default=Path("eval_sets/gal"))
    parser.add_argument(
        "--size",
        type=int,
        default=None,
        help="chunk budget; omit to build exactly what the config declares",
    )
    parser.add_argument("--k", type=int, default=5, help="chunks retrieved per item")
    parser.add_argument(
        "--context-characters",
        type=int,
        default=CONTEXT_CHARACTERS,
        help="ceiling on retrieved text reaching the prompt; recorded in the run",
    )
    parser.add_argument(
        "--reformulations",
        type=Path,
        default=None,
        help=(
            "reformulations.jsonl from a manifested run of scripts/reformulate_queries.py: "
            "retrieval then searches with the generator's query instead of the statement "
            "(D99). Every scored item must have one."
        ),
    )
    parser.add_argument("--limit", type=int, default=None, help="score only the first N items")
    parser.add_argument("--output-root", type=Path, default=Path("results"))
    return parser


def read_reformulations(path: Path, item_ids: Sequence[str]) -> dict[str, str] | str:
    """The per-item queries, or the sentence refusing to run (D99).

    Refused, never partially applied: an item with no reformulation would be
    retrieved with its statement while the run's scope says `reformulated`, so a
    single missing query would make the cell a mixture of two conditions. The
    file must also sit in a manifested run directory --- a loose file has no
    model, no prompt hash and no commit behind it.
    """
    if not path.is_file():
        return f"{path} is not a file"
    if not (path.parent / MANIFEST_FILENAME).is_file():
        return f"{path} is not in a manifested run directory; its provenance is unknown"
    found: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            if record.get("query"):
                found[str(record["item_id"])] = str(record["query"])
    missing = [item_id for item_id in item_ids if item_id not in found]
    if missing:
        return (
            f"{len(missing)} scored item(s) have no reformulation in {path} "
            f"({', '.join(missing[:5])}). Run scripts/reformulate_queries.py --all-items."
        )
    return found


def checkpoint_path(
    output_root: Path,
    experiment_id: str,
    config_hash: str,
    *,
    size: int,
    k: int,
    context_characters: int,
    query: str = "statement",
) -> Path:
    """Where one condition's per-item checkpoint lives (D64).

    The name carries the budget, the cut-off and the context ceiling as well as
    the config hash, because **none of the three is in the config** --- all are
    flags. Two runs of one arm that differ in any of them hash identically, so a
    name missing one lets the second run resume the first and report one
    condition as the other, silently, with every item already "done".

    The ceiling was the missing one until 2026-09-11: a `k=20` pass with the
    ceiling raised would have resumed the completed `k=20` pass at 8,000
    characters and re-printed its numbers (D95). `query` joined them on
    2026-09-13, for the same reason and before the same mistake: a pass that
    retrieves with the reformulated query (D99) is a different condition from one
    that retrieves with the statement, and nothing else in the name would say so.
    """
    return (
        output_root
        / "rq1_downstream"
        / experiment_id
        / (f".checkpoint-{config_hash[:16]}.size{size}.k{k}.ctx{context_characters}.q{query}.jsonl")
    )


def refuse_config(config: Any, config_path: Path) -> str | None:
    """Everything refusable about the config, or ``None``.

    Called **before the index is built**, which is minutes of GPU and a quarter
    hour of CPU. `prepare_arm` in the retrieval half earned that position by
    costing one: its dirty-worktree check used to run at the very end, so a run
    that could never be recorded still paid for its index first.
    """
    if "agent_loop" in config.extras:
        # This script is the fixed-position pipeline, which is RQ2's CONTROL
        # (`experiments/rq2_agentic/control.yaml`, D117) --- so the refusal cannot
        # be "an RQ2 config": it is the loop that this script cannot run. The
        # agentic config would otherwise load cleanly, every block but the loop
        # being the control's, and write the control's figures under the agentic
        # arm's identifier (D114).
        return (
            f"{config_path} declares `extras.agent_loop`. This script runs retrieval at a "
            "fixed position, which is RQ2's control arm, not its agentic arm; the loop has "
            "its own runner."
        )
    if config.agent is None or config.validator is None or config.verifier is None:
        # Named rather than defaulted: the downstream half needs a generator, a
        # CAS and a judge, and picking any of them here would put a component
        # outside the manifest --- the failure D29 refuses for the extractor.
        return (
            f"{config_path} declares no agent, verifier or validator, so there is nothing "
            "to run downstream. RQ1's retrieval configs describe an index; the downstream "
            "half additionally needs the three components RQ3 uses."
        )
    # `attach_chunks` is what puts the chunk's text in the hit, and the generator
    # has nothing to put in the prompt without it --- it would build an empty
    # context that reads downstream as "retrieval found nothing". Required from
    # the config rather than forced here: it changes what the retriever returns,
    # so it belongs in the file the manifest records, next to `top_k`.
    assert config.retriever is not None  # guaranteed by `prepare_arm`
    if not config.retriever.params.get("attach_chunks"):
        return (
            f"{config_path} declares `attach_chunks: false`, so its hits carry ids and no "
            "text and the generator would be handed an empty context. The retrieval half "
            "wants it false --- it scores ids and never reads a chunk --- so the downstream "
            "half needs its own config rather than a flag flipped here."
        )
    return None


#: The flags a config may pin under `extras.retrieval_cell`, and the attribute
#: of the parsed arguments each one is compared with.
_CELL_FLAGS = {
    "size": "size",
    "k": "k",
    "context_characters": "context_characters",
    "reformulations": "reformulations",
}


def refuse_cell(config: Any, args: argparse.Namespace) -> str | None:
    """A config that pins its retrieval cell must be run at that cell, or not at all.

    The cell is flags, not config (see `checkpoint_path`), which RQ1 can live with
    because each run names its cell in its own scope. RQ5 cannot: its arms are
    six files that must share one cell (D111), and a sixth job launched with
    `K=5` would put one model in a different condition from the other two with
    nothing to catch it. A config without `retrieval_cell` is not checked.
    """
    pinned = config.extras.get("retrieval_cell")
    if pinned is None:
        return None
    if not isinstance(pinned, Mapping) or set(pinned) != set(_CELL_FLAGS):
        return f"extras.retrieval_cell must name exactly {sorted(_CELL_FLAGS)}, got {pinned!r}"
    for key, attribute in _CELL_FLAGS.items():
        given = getattr(args, attribute)
        expected = pinned[key]
        if key == "reformulations":
            given = None if given is None else Path(given).as_posix()
        if given != expected:
            return (
                f"the config pins {key}={expected!r} and the run was launched with "
                f"{given!r}. Its arms share one retrieval cell; run it at that cell."
            )
    return None


def build_trio(config: Any, config_path: Path) -> tuple[Any, Any, Any] | None:
    """The generator, the CAS and the judge --- or ``None``, having said why.

    `build_component` returns ``None`` for a kind whose optional dependency is
    absent, and a caller that does not check reaches an attribute error a few
    lines later, which reads as a bug in the component rather than as the missing
    extra it is. `scripts/extract_corpus.py` carried exactly that shape until a
    type check found it.
    """
    backend = build_component("llm_backend", config.llm_backend) if config.llm_backend else None
    # RQ5 varies the generator at a fixed judge, so the judge may declare its own
    # model (D111); without one it is handed the generator's, as before.
    judge_backend = (
        build_component("llm_backend", config.validator_backend)
        if config.validator_backend is not None
        else backend
    )
    inner = build_component("agent", config.agent, backend=backend)
    verifier = build_component("verifier", config.verifier)
    validator = build_component("validator", config.validator, backend=judge_backend)
    if inner is None or verifier is None or validator is None:
        unbuilt = [
            stage
            for stage, component in (
                ("agent", inner),
                ("verifier", verifier),
                ("validator", validator),
            )
            if component is None
        ]
        print(
            f"{config_path} names {unbuilt}, and they did not build --- normally a missing "
            "optional extra. Nothing downstream can run without all three.",
            file=sys.stderr,
        )
        return None
    return inner, verifier, validator


def write_run(
    config: Any,
    arm: Any,
    built: Any,
    evaluation: Any,
    generator: RetrievingSolutionGenerator,
    *,
    args: argparse.Namespace,
    n_items: int,
) -> Path:
    """A manifested run directory, with the three files a downstream arm owes.

    The budget, the cut-off and the context ceiling ride in the notes because
    none of them is in the config --- all three are flags, so a manifest without
    them could not tell two runs of one arm apart.
    """
    manifest = build_run_manifest(
        config,
        SeedState(seed=config.seed, caveats=("retrieval is deterministic; generation is not",)),
        components=list(built.components),
        git_state=arm.git_state,
        notes=(
            f"RQ1 downstream half; budget {built.size}; k {args.k}; "
            f"context ceiling {args.context_characters} characters; "
            f"query statement (D79); {n_items} items"
            + ("; LIMITED RUN, not reportable" if args.limit else "")
        ),
    )
    run_dir: Path = args.output_root / "rq1_downstream" / config.experiment_id / manifest.run_id
    scope: dict[str, object] = {
        "arm": config.experiment_id,
        "size": built.size,
        "k": args.k,
        # In the results, not only in the manifest notes: the reader and the
        # table key a cell on it, and two runs at one budget and `k` but
        # different ceilings are two conditions (D95).
        "context_characters": args.context_characters,
        # The query the RETRIEVER was given. The generator always sees the
        # statement; what changes is the search (D99), and a cell is keyed on it
        # like it is keyed on the ceiling.
        "query_formulation": "reformulated" if args.reformulations else "statement",
    }
    with ResultsWriter(run_dir, manifest) as writer:
        writer.write_json(
            "summary_downstream.json", summarise_gal(list(evaluation.results)) | scope
        )
        writer.write_json(
            "correctness_downstream.json",
            scope
            | {
                "limited": args.limit is not None,
                "report": aggregate_correctness(list(evaluation.records)).as_rows()
                if evaluation.records
                else None,
                "reason": None if evaluation.records else "the evaluation set scored no items",
            },
        )
        # Chunk ids and scores, never the text: the ids name the chunks in an
        # index rebuilt from the sources, and a copy of the text is one more
        # derived artefact that could stop matching them (D47).
        writer.write_json(
            "retrieval_context.json",
            [json.loads(record.model_dump_json()) for record in generator.records],
        )
    return run_dir


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rq1 = _rq1()

    try:
        corpora = rq1.read_books(args.data_dir)
    except FileNotFoundError as missing:
        print(missing, file=sys.stderr)
        return 2

    prepared = rq1.prepare_arm(args.config)
    if isinstance(prepared, str):
        print(prepared, file=sys.stderr)
        return 2
    arm = prepared

    config = load_experiment_config(args.config)
    refusal = refuse_config(config, args.config) or refuse_cell(config, args)
    if refusal is not None:
        print(refusal, file=sys.stderr)
        return 2

    # The index this arm retrieves from --- built by the retrieval half's own
    # code, at the same budget, so both halves measure one chunker.
    built = rq1.index_for(arm, corpora, args.size)

    trio = build_trio(config, args.config)
    if trio is None:
        return 2
    inner, verifier, validator = trio

    items = list(load_gal_items(args.items))
    if args.limit is not None:
        items = items[: args.limit]
        print(
            f"--limit {args.limit}: NO FIGURE FROM THIS RUN IS REPORTABLE. It exists to "
            "exercise the chain, not to measure it.",
            file=sys.stderr,
        )

    queries: dict[str, str] = {}
    if args.reformulations is not None:
        loaded = read_reformulations(args.reformulations, [item.item_id for item in items])
        if isinstance(loaded, str):
            print(loaded, file=sys.stderr)
            return 2
        queries = loaded

    generator = RetrievingSolutionGenerator(
        retriever=built.retriever,
        generator=inner,
        k=args.k,
        max_context_characters=args.context_characters,
        query_characters=rq1.QUERY_CHARACTERS,
        queries=queries,
    )

    print(
        f"arm: {config.experiment_id} ({built.strategy}, budget {built.size}); "
        f"k={args.k}; {len(items)} items",
        file=sys.stderr,
    )

    # PER ITEM, like the GAL leg (D64): four arms over 312 items is four long
    # jobs, and an interruption without one throws away a whole pass.
    #
    # The name carries the budget and `k` as well as the config hash, because
    # NEITHER IS IN THE CONFIG --- both are flags. Two runs of one arm at
    # different cut-offs hash identically, so a hash-only name would let the
    # second resume the first and report one condition as the other. It is the
    # same defect `--sizes` had against the no-overlap control.
    #
    # `experiment_id` keeps it out of RQ3's directory: `rq3_gal_final` measures
    # the system WITHOUT retrieval and stays valid as the control arm (D83), and
    # a shared checkpoint would merge the two conditions into one measurement.
    checkpoint = checkpoint_path(
        args.output_root,
        config.experiment_id,
        config.config_hash(),
        size=built.size,
        k=args.k,
        context_characters=args.context_characters,
        query="reformulated" if args.reformulations else "statement",
    )
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    assert_not_versioned(checkpoint, reason="RQ1 downstream run checkpoint")

    evaluation = evaluate_gal(
        items,
        generator=generator,
        verifier=verifier,
        validator=validator,
        content_root=args.content_root,
        checkpoint=checkpoint,
    )

    run_dir = write_run(
        config,
        arm,
        built,
        evaluation,
        generator,
        args=args,
        n_items=len(items),
    )
    print(f"\nwrote {run_dir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
