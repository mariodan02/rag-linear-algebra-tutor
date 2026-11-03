"""Rewrite each GAL exercise as a search query in the textbook's vocabulary (D99).

    python scripts/reformulate_queries.py --config experiments/retrieval_v2/reformulation.yaml

**Why.** Retrieval v2 measured three index-side levers --- headings in the
embedded text, BM25, a rank fusion --- and none moved the level (D97, D98). The
reading those results left is that the limit is not *which index* is asked but
*what is asked of it*: the query is the bare statement, full of matrix entries
and parameters, and the theorem that solves it does not share its words. This
script asks the generator the question a student asks before opening the book ---
*which concepts and results does this exercise need?* --- and writes the answer
down, so the retrieval sweep can search with it.

**A fixed step, not an agent.** One call per item, before retrieval, with no
retrieval feedback, no retry on a poor ranking and no decision about whether to
search at all. That is the boundary with RQ2: an agent that reformulates in a
loop is what RQ2 measures, and this is the strongest *non-agentic* baseline it
can be measured against.

**It must not answer the exercise.** `rq1_retrieval.py` records why RQ1 refused
model-written queries: expansion "risks injecting the answer into the question".
The prompt below forbids solving, computing and restating numbers, and a reply
that carries a digit sequence the statement did not contain is recorded as such
(`carries_new_numbers`) so a reader can see how often the rule was broken rather
than trust that it held.

**Where the text goes.** A reformulation is derived from an exercise statement,
so like every derived artefact (D47) it is written under `results/` --- ignored
by git --- with a run manifest naming the model, the prompt hash and the commit,
exactly like a retrieval run. `assert_not_versioned` refuses any other destination.

**Resumable.** Replies are appended one item at a time and an existing file is
read back first, so an interrupted pass loses one call rather than three hundred.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from linalg_rag.config import load_experiment_config  # noqa: E402
from linalg_rag.evaluation.relevance import load_relevance  # noqa: E402
from linalg_rag.manifest import build_run_manifest, capture_git_state  # noqa: E402
from linalg_rag.models.registry import build_component  # noqa: E402
from linalg_rag.protocols import ChatMessage, GenerationParams, MessageRole  # noqa: E402
from linalg_rag.safety import assert_not_versioned  # noqa: E402
from linalg_rag.seeding import SeedState  # noqa: E402

#: Versioned with the code, hashed into every output. Italian because the corpus
#: is, and a query in another language would be a second change hidden inside the
#: first. It names what to write and three things not to: the solution, the
#: numbers, and anything outside the course.
SYSTEM_PROMPT = """\
Sei un docente di Geometria e Algebra Lineare. Ti viene dato il testo di un \
esercizio. NON devi risolverlo.

Il tuo compito e' scrivere una query di ricerca per trovare, nel libro di teoria \
del corso, le definizioni, i teoremi e i metodi che servono per risolverlo.

Regole:
- scrivi solo concetti, nomi di teoremi e tecniche (per esempio: "rango di una \
matrice", "teorema di Rouche'-Capelli", "autovalori e autovettori", \
"diagonalizzabilita'", "base di un sottospazio");
- non risolvere l'esercizio, non fare calcoli, non riportare numeri, matrici o \
valori dei parametri;
- in italiano, al massimo 40 parole.

Rispondi con UNA sola riga che comincia con QUERY: seguita dalla query."""

#: The line the reply must contain. Anything before it --- a reasoning model's
#: preamble --- is discarded, and a reply without it is a failure, not a query.
_QUERY_LINE = re.compile(r"^\s*QUERY:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
_NUMBER = re.compile(r"\d+")

#: A generous cap on what reaches the retriever. The prompt asks for 40 words;
#: this only stops a runaway reply from becoming a 5,000-character query.
MAX_QUERY_CHARACTERS = 600

#: How many consecutive failures, from the first call, stop the pass. Ten is
#: enough to tell a format mismatch from a flaky reply and costs a minute.
EARLY_ABORT_AFTER = 10


def prompt_hash() -> str:
    return hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:16]


def parse_reply(text: str) -> str | None:
    """The query in ``text``, or ``None`` when the reply carries no ``QUERY:`` line.

    The *last* such line wins: a model that drafts and then corrects itself puts
    the correction last, and taking the first would keep the draft.
    """
    found = _QUERY_LINE.findall(text)
    if not found:
        return None
    query = " ".join(found[-1].split()).strip().strip('"').strip()
    return query[:MAX_QUERY_CHARACTERS] or None


def new_numbers(query: str, statement: str) -> list[str]:
    """Digit sequences in ``query`` that the statement does not contain.

    Not a refusal: "teorema 3.2" is a legitimate query and a matrix entry is
    not, and nothing here can tell them apart. It is counted so the rule the
    prompt states can be checked against what the model did.
    """
    present = set(_NUMBER.findall(statement))
    return sorted({number for number in _NUMBER.findall(query) if number not in present})


def read_done(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    done: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            done[str(record["item_id"])] = record
    return done


def items_to_reformulate(args: argparse.Namespace) -> list[Path]:
    """The statements to rewrite, judged items first.

    The retrieval sweep scores the judged 287 and reads them in this order, so
    `--limit N` here covers exactly the `--limit N` there. `--all-items` appends
    the remaining statements, which the downstream half needs: an item without a
    query would be retrieved with its statement while the run's scope claims the
    reformulated condition.
    """
    judged = list(load_relevance(args.judgements).judged_items())
    wanted = judged
    if args.all_items:
        rest = sorted(path.stem for path in args.problems.glob("*.tex") if path.stem not in judged)
        wanted = judged + rest
    paths = [args.problems / f"{item_id}.tex" for item_id in wanted[: args.limit]]
    return [path for path in paths if path.is_file()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("experiments/retrieval_v2/reformulation.yaml")
    )
    parser.add_argument("--problems", type=Path, default=Path("eval_sets/gal/problems"))
    parser.add_argument("--judgements", type=Path, default=Path("eval_sets/gal/relevance.yaml"))
    parser.add_argument("--output-root", type=Path, default=Path("results"))
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="resume into an existing run directory instead of starting a new one",
    )
    parser.add_argument(
        "--all-items",
        action="store_true",
        help=(
            "every problem statement, not only the judged ones. The retrieval sweep "
            "scores the judged 287; the downstream half solves all 312, and an item "
            "without a query there would be retrieved with its statement while the run "
            "claims otherwise (D99)"
        ),
    )
    parser.add_argument("--limit", type=int, default=None, help="only the first N items")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_experiment_config(args.config)
    if config.llm_backend is None:
        print(f"{args.config} configures no llm_backend", file=sys.stderr)
        return 2
    git_state = capture_git_state()
    if git_state.dirty and not config.allow_dirty_worktree:
        print("refusing to start: the working tree is dirty", file=sys.stderr)
        return 2

    backend = build_component("llm_backend", config.llm_backend)
    assert backend is not None  # the config names one, checked above
    # The JUDGED items, in the order the retrieval sweep reads them. Retrieval is
    # scored over those alone, and taking them in the same order is what makes
    # `--limit N` here cover exactly the `--limit N` there --- the first N files
    # on disk would not, because 25 unjudged items sit among them.
    problems = items_to_reformulate(args)
    if not problems:
        print(f"no problem statements under {args.problems}", file=sys.stderr)
        return 2

    manifest = build_run_manifest(
        config,
        SeedState(
            seed=config.seed,
            caveats=("temperature 0; a served model is not bit-reproducible across hardware",),
        ),
        components=[],
        git_state=git_state,
        notes=(
            f"query reformulation (D99); prompt sha256 {prompt_hash()}; "
            f"{len(problems)} problem statements"
        ),
    )
    run_dir = args.run_dir or (
        args.output_root / "reformulations" / config.experiment_id / manifest.run_id
    )
    assert_not_versioned(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "run_manifest.json"
    if not manifest_path.is_file():
        manifest_path.write_text(
            json.dumps(manifest.model_dump(mode="json"), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    replies = run_dir / "reformulations.jsonl"
    done = read_done(replies)

    params = GenerationParams(temperature=0.0, max_output_tokens=2048, seed=config.seed)
    failures = 0
    attempted = 0
    with replies.open("a", encoding="utf-8") as sink:
        for position, path in enumerate(problems, start=1):
            item_id = path.stem
            # Only an item with a query is done: a failed call is retried on
            # resume, and its earlier failure line is superseded by `read_done`,
            # which keeps the last record per item.
            if done.get(item_id, {}).get("query"):
                continue
            statement = path.read_text(encoding="utf-8")
            record: dict[str, Any] = {"item_id": item_id, "prompt_sha256": prompt_hash()}
            try:
                response = backend.generate(
                    (
                        ChatMessage(role=MessageRole.SYSTEM, content=SYSTEM_PROMPT),
                        ChatMessage(role=MessageRole.USER, content=statement),
                    ),
                    params,
                )
            except Exception as exc:  # recorded per item; one bad call is not the pass
                record |= {"query": None, "error": f"{type(exc).__name__}: {exc}"}
            else:
                query = parse_reply(response.text)
                record |= {
                    "query": query,
                    "finish_reason": response.finish_reason,
                    "error": None if query else "reply carries no QUERY: line",
                    "carries_new_numbers": new_numbers(query, statement) if query else [],
                }
            attempted += 1
            if record["query"] is None:
                failures += 1
            if attempted == EARLY_ABORT_AFTER and failures == attempted:
                # Every reply so far lacked a query line: the prompt and this
                # model do not agree on the format, and three hundred more calls
                # would only confirm it at the price of an allocation.
                print(
                    f"the first {attempted} replies carry no QUERY: line; aborting. "
                    f"Last error: {record['error']}",
                    file=sys.stderr,
                )
                return 3
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
            sink.flush()
            shown = str(record["query"])[:90]
            print(f"[{position}/{len(problems)}] {item_id}: {shown}", file=sys.stderr)

    final = read_done(replies)
    missing = sorted(item for item, record in final.items() if not record.get("query"))
    with_numbers = sum(1 for record in final.values() if record.get("carries_new_numbers"))
    print(
        f"\nwrote {replies}\n{len(final)} items, {len(missing)} without a query, "
        f"{with_numbers} carrying numbers absent from their statement",
        file=sys.stderr,
    )
    if missing:
        print(f"without a query: {', '.join(missing[:10])}", file=sys.stderr)
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
