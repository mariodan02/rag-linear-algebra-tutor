"""Why does the long context answer worse? The mechanism, not a second verdict.

    python scripts/rq4_discordant.py --out results

**The question D115 could not ask.** Its criterion compared arms: book order is
not competitive with RAG, and sits below not retrieving at all. That is a
statement about cells. It cannot say *where* the deficit comes from --- whether
the model is distracted by what is far away, cites the book instead of computing,
writes shorter derivations, or simply answers worse everywhere.

**Everything here is a join over runs that already happened** (D113's six), read
from their checkpoints. No GPU, no generation, and no corpus text: the step
statements are the model's own prose, and only counts derived from them are
written.

**It is conditional on an outcome nobody chose in advance**, so it is read as a
diagnosis and never as a second verdict --- the distinction D101 had to draw for
RQ1, one research question along. The cell is D115's: the judge on the
fully-verifiable stratum, on the items all six arms received.

**Five joins, each able to come out negative, and stated that way if it does.**

* the discordance matrices against RAG and against no retrieval: which items each
  arm got that the other missed;
* accuracy by the length of the solution in steps, because a shorter derivation
  is a different thing to judge;
* how long the solutions are, in steps and in characters of the model's prose;
* attribution cues (D37) per arm: whether the book in the prompt makes the model
  cite rather than compute;
* accuracy by where the cited units already stand in the book-order context, in
  thirds --- the positional question asked of the arrangement that moves nothing.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

import rq4_report  # noqa: E402

from linalg_rag.config import canonical_hash  # noqa: E402
from linalg_rag.evaluation.attribution import (  # noqa: E402
    detect_attribution,
    fired_kinds,
    load_attribution_rule,
)
from linalg_rag.manifest import (  # noqa: E402
    MANIFEST_SCHEMA_VERSION,
    ResultsWriter,
    RunManifest,
    capture_environment,
    capture_git_state,
)
from linalg_rag.seeding import SeedState  # noqa: E402

EXPERIMENT_ID = "rq4_discordant"

#: The arms this join reads, by the names `rq4_report` gives them.
BOOK_ORDER, RAG, CONTROL = rq4_report.BOOK_ORDER, rq4_report.RAG, rq4_report.CONTROL

#: Cues written for this corpus and still `provenance: draft` (D37): a count from
#: them is a count about the cue list, and the rows say so.
CUES = _ROOT / "eval_sets" / "attribution" / "cues_it.yaml"


def payloads(path: Path) -> dict[str, dict[str, Any]]:
    """Whole checkpoint lines by item, decided lines winning over errored ones."""
    per: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        item_id = str(payload["result"]["item_id"])
        if item_id in per and payload["result"].get("error"):
            continue
        per[item_id] = payload
    return per


def sound(payload: Mapping[str, Any]) -> bool | None:
    """The judge's verdict on the item, or `None` where it has none."""
    verdict = payload["result"].get("judge_sound")
    return None if verdict is None else bool(verdict)


def prose(payload: Mapping[str, Any]) -> str:
    """The model's own steps, joined. Never written out, only measured."""
    return " ".join(str(step["statement"]) for step in payload.get("steps") or ())


def discordance(a: Mapping[str, Any], b: Mapping[str, Any], items: Sequence[str]) -> dict[str, int]:
    """How two arms' judgements on the same items fall out."""
    counts = Counter((sound(a[i]), sound(b[i])) for i in items)
    return {
        "both_right": counts[(True, True)],
        "both_wrong": counts[(False, False)],
        "only_first_right": counts[(True, False)],
        "only_second_right": counts[(False, True)],
        "undecided_either": sum(n for (x, y), n in counts.items() if x is None or y is None),
    }


def steps_bucket(n_steps: int) -> str:
    return "<=5" if n_steps <= 5 else ("6-8" if n_steps <= 8 else ">=9")


def by_steps(per: Mapping[str, Any], items: Sequence[str]) -> list[dict[str, Any]]:
    """Accuracy within each solution-length bucket: a deficit that survives here
    is not the model merely writing less."""
    buckets: dict[str, list[bool]] = {}
    for item in items:
        verdict = sound(per[item])
        if verdict is None:
            continue
        buckets.setdefault(steps_bucket(int(per[item]["result"]["n_steps"])), []).append(verdict)
    return [
        {
            "steps": bucket,
            "correct": sum(values),
            "decided": len(values),
            "accuracy": sum(values) / len(values),
        }
        for bucket, values in sorted(buckets.items())
    ]


def length_row(per: Mapping[str, Any], items: Sequence[str]) -> dict[str, Any]:
    steps = [int(per[i]["result"]["n_steps"]) for i in items if not per[i]["result"].get("error")]
    characters = [len(prose(per[i])) for i in items if not per[i]["result"].get("error")]
    return {
        "median_steps": statistics.median(steps) if steps else None,
        "median_characters": statistics.median(characters) if characters else None,
        "not_scored": sum(1 for i in items if per[i]["result"].get("error")),
    }


def attribution_row(per: Mapping[str, Any], items: Sequence[str]) -> dict[str, Any]:
    """Items whose prose fires an attribution cue, and which kinds (D37)."""
    rule = load_attribution_rule(CUES, allow_draft=True)
    kinds: Counter[str] = Counter()
    with_cue = 0
    for item in items:
        cues = detect_attribution(prose(per[item]), rule)
        if cues:
            with_cue += 1
            kinds.update(kind.value for kind in fired_kinds(cues, rule))
    return {
        "items_with_cue": with_cue,
        "items": len(items),
        "kinds": json.dumps(dict(kinds), sort_keys=True),
        "cue_provenance": "draft (D37): a count about the cue list as much as about the prose",
    }


def by_position(
    per: Mapping[str, Any], records: Sequence[Mapping[str, Any]], items: Sequence[str]
) -> list[dict[str, Any]]:
    """Accuracy by where the cited units already stand in the book-order context.

    The positional question asked of the arrangement that moves nothing: if the
    model reads the far end of a long prompt worse, the thirds separate.
    """
    offsets = {
        str(r["item_id"]): int(r["cited_token_offset"])
        for r in records
        if r.get("cited_token_offset") is not None
    }
    pairs = sorted(
        (offsets[i], sound(per[i])) for i in items if i in offsets and sound(per[i]) is not None
    )
    if not pairs:
        return []
    third = max(1, len(pairs) // 3)
    rows = []
    for label, chunk in (
        ("first_third", pairs[:third]),
        ("middle_third", pairs[third : 2 * third]),
        ("last_third", pairs[2 * third :]),
    ):
        correct = sum(1 for _, verdict in chunk if verdict)
        rows.append(
            {
                "third": label,
                "correct": correct,
                "decided": len(chunk),
                "accuracy": correct / len(chunk),
                "token_offset_low": chunk[0][0],
                "token_offset_high": chunk[-1][0],
            }
        )
    return rows


def book_order_records(results: Path) -> list[dict[str, Any]]:
    """The per-item records of the BOOK-ORDER run, chosen by what they say.

    Not the newest file: the four arrangements write the same filename in sibling
    run directories, and taking the newest silently read `relevant_last`'s
    offsets --- every one of them above 170,000 tokens, which is what made the
    mistake visible. A record names its own position, so the file is chosen by
    that and a mismatch is an error rather than a wrong table.
    """
    found: list[dict[str, Any]] = []
    for path in (results / "rq4_long_context" / "rq4_long_context").glob(
        "*/long_context_records.json"
    ):
        rows = json.loads(path.read_text(encoding="utf-8"))
        if rows and all(row.get("position") == "book_order" for row in rows):
            found.append(rows)
    if len(found) != 1:
        raise SystemExit(f"trovate {len(found)} corse in ordine dei libri: ne serve una")
    return found[0]  # type: ignore[return-value]


def build_manifest(sources: Mapping[str, str], commit: str, items: int) -> RunManifest:
    snapshot: dict[str, Any] = {
        "reads": dict(sources),
        "source_commit": commit,
        "cell": list(rq4_report.PRIMARY),
        "items": items,
        "cues": str(CUES.relative_to(_ROOT)),
    }
    return RunManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        run_id=f"{EXPERIMENT_ID}-{canonical_hash(snapshot)[:12]}",
        created_at=dt.datetime.now(dt.UTC).isoformat(),
        experiment_id=EXPERIMENT_ID,
        research_question="rq4",
        config_hash=canonical_hash(snapshot),
        config_snapshot=snapshot,
        git=capture_git_state(),
        seeds=SeedState(seed=0, caveats=("a join over finished runs; nothing is sampled",)),
        environment=capture_environment(),
        notes=(
            "RQ4 mechanism analysis, conditional on D115's outcome and never a second "
            f"verdict; the runs it reads are at {commit}"
        ),
    )


def gather(results: Path) -> tuple[dict[str, dict[str, Any]], list[str], dict[str, str], str]:
    """The three arms' payloads, the items they share in D115's stratum, and
    where they came from."""
    loaded, sources, commits = rq4_report.load_arms(results)
    if len(commits) != 1:
        raise SystemExit(f"le corse nominano {len(commits)} commit: rifiuto (D113)")
    common = set.intersection(*(set(items) for items in loaded.values()))
    per_arm = {
        name: payloads(rq4_report.newest_checkpoint(results, arm))  # type: ignore[arg-type]
        for arm in rq4_report.arms()
        for name in (arm.name,)
        if name in (BOOK_ORDER, RAG, CONTROL)
    }
    stratum = rq4_report.PRIMARY[0]
    items = sorted(i for i in common if per_arm[BOOK_ORDER][i]["result"]["stratum"] == stratum)
    return per_arm, items, sources, next(iter(commits))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=_ROOT / "results")
    parser.add_argument("--out", type=Path, default=None, help="write a manifested run here")
    args = parser.parse_args(argv)

    per_arm, items, sources, commit = gather(args.results)
    book = per_arm[BOOK_ORDER]
    pairs = {"vs_rag": discordance(book, per_arm[RAG], items)} | {
        "vs_no_retrieval": discordance(book, per_arm[CONTROL], items)
    }
    lengths = {name: length_row(per, items) for name, per in per_arm.items()}
    buckets = {name: by_steps(per, items) for name, per in per_arm.items()}
    cues = {name: attribution_row(per, items) for name, per in per_arm.items()}
    records = book_order_records(args.results)
    thirds = by_position(book, records, items)

    print(f"commit {commit[:8]}; {len(items)} item nello strato {rq4_report.PRIMARY[0]}")
    for name, counts in pairs.items():
        print(f"ordine dei libri {name}: {counts}")
    for name in per_arm:
        print(f"{name:14} lunghezza {lengths[name]}; per passi {buckets[name]}")
        print(f"{'':14} attribuzione {cues[name]}")
    print(f"per posizione nel contesto (ordine dei libri): {thirds}")

    if args.out is not None:
        manifest = build_manifest(sources, commit, len(items))
        run_dir = args.out / EXPERIMENT_ID / manifest.run_id
        with ResultsWriter(run_dir, manifest) as writer:
            writer.write_json(
                "rq4_mechanism.json",
                {
                    "cell": list(rq4_report.PRIMARY),
                    "items": len(items),
                    "discordance": pairs,
                    "length": lengths,
                    "accuracy_by_steps": buckets,
                    "attribution": cues,
                    "accuracy_by_position": thirds,
                },
            )
        print(f"\nwrote {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
