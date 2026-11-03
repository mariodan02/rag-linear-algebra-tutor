"""RQ4, read: long context against RAG and against nothing, per item, with costs.

    python scripts/rq4_report.py

**Six arms, one commit** (D113): the four long-context arrangements (D110), RQ5's
Nemotron arm with retrieval in D100's cell, and the same arm without retrieval.
The report refuses to print if their manifests name more than one commit, because
two arms at different code are not one design --- the reason D111 re-runs
Nemotron inside RQ5 rather than reusing closed runs.

**The same items for every arm.** The three moved arrangements score only the 287
items with a judgement (D55), the other three arms score all 312. Every
comparison is made on the items all six arms were asked, and the book-order,
RAG and control arms are also shown on their full set, labelled as such, so the
restriction is visible rather than silent.

**Per item, from the checkpoints** (D64): the aggregate each run writes is over
its own items, which is exactly what cannot be compared here. A later line for
an item replaces an earlier one, and a decided line outranks an error line, as
`gal_harness._read_checkpoint` does; unlike it, an item that only ever failed is
kept, as not scored, so the failure rate can be reported.

**Correctness per stratum and per instrument, never merged** (D1), with the
denominator beside every rate and the binomial standard error as a *floor* on the
uncertainty, as in `rq1_downstream_report.py`.

**Cost per item, beside correctness**: the generator's prompt and completion
tokens and wall-clock, including items whose generation failed (which carry
their spend since e7ba04f), and the judge's separately. `None` is unknown and
is counted, never read as zero (D7). No price is applied: the price list is not
chosen (`docs/DECISIONS.md`, open questions §15).

**The verdicts are D115's, declared before any accuracy was read.** One cell
decides --- the judge on the fully-verifiable stratum, as in D100 --- and every
other cell is printed without one. Book order against RAG decides whether long
context is competitive; each moved arrangement against book order decides whether
position matters; a failure rate that differs by more than two combined standard
errors makes the accuracy comparison NOT COMPARABLE instead. Costs are ratios with
no threshold. Nothing here may be re-cut afterwards by choosing a stratum, an
instrument or an arrangement that reads better.

**`--out` writes what it printed**, as a manifested run: one CSV row per arm,
stratum and instrument with its counts and costs, the verdicts as JSON, and a
manifest naming the six source runs' commit and the digest of every checkpoint
read. A figure reaches the thesis through a generated table, and a table is built
from a manifested result, never from a terminal.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import statistics
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

EXPERIMENT_ID = "rq4_report"

STRATA = ("fully_verifiable", "partially_verifiable", "not_verifiable")
INSTRUMENTS = ("cas", "llm_judge")
POSITIONS = ("book_order", "relevant_first", "relevant_middle", "relevant_last")


class Arm(NamedTuple):
    """Where one arm's per-item outcomes and run manifests live."""

    name: str
    checkpoint_glob: str
    runs_dir: str
    position: str | None = None


def arms() -> list[Arm]:
    long_context = [
        Arm(
            name=f"long_context/{position}",
            checkpoint_glob=f"rq4_long_context/rq4_long_context/.checkpoint-*.{position}.jsonl",
            runs_dir="rq4_long_context/rq4_long_context",
            position=position,
        )
        for position in POSITIONS
    ]
    return [
        *long_context,
        Arm(
            name="rag (D100 cell)",
            checkpoint_glob=(
                "rq1_downstream/rq5_nemotron_retrieval/"
                ".checkpoint-*.size2048.k20.ctx28000.qreformulated.jsonl"
            ),
            runs_dir="rq1_downstream/rq5_nemotron_retrieval",
        ),
        Arm(
            name="no retrieval",
            checkpoint_glob="rq5_nemotron_no_retrieval/.checkpoint-*.jsonl",
            runs_dir="rq5_nemotron_no_retrieval",
        ),
    ]


class Item(NamedTuple):
    """One item's outcome in one arm: its records, or the reason it has none."""

    item_id: str
    stratum: str
    error: str | None
    #: `(instrument) -> correct`, where `None` is undecided.
    correct: Mapping[str, bool | None]
    generator_prompt_tokens: int | None
    generator_completion_tokens: int | None
    latency_ms: float | None
    judge_prompt_tokens: int | None


def read_checkpoint(lines: Iterable[str]) -> dict[str, Item]:
    """Per-item outcomes: the latest line wins, but a decided one outranks an error."""
    items: dict[str, Item] = {}
    for line in lines:
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
            result = payload["result"]
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
        item = Item(
            item_id=str(result["item_id"]),
            stratum=str(result["stratum"]),
            error=result.get("error"),
            correct={str(r["instrument"]): r.get("correct") for r in payload.get("records", [])},
            generator_prompt_tokens=result.get("generator_prompt_tokens"),
            generator_completion_tokens=result.get("generator_completion_tokens"),
            latency_ms=result.get("latency_ms"),
            judge_prompt_tokens=result.get("judge_prompt_tokens"),
        )
        earlier = items.get(item.item_id)
        if item.error and earlier is not None and not earlier.error:
            continue
        items[item.item_id] = item
    return items


def newest_checkpoint(results: Path, arm: Arm) -> Path | None:
    found = sorted(results.glob(arm.checkpoint_glob), key=lambda p: p.stat().st_mtime)
    return found[-1] if found else None


def commits_of(results: Path, arm: Arm) -> set[str]:
    """The commits named by the arm's non-limited run manifests."""
    commits: set[str] = set()
    for manifest in (results / arm.runs_dir).glob("*/run_manifest.json"):
        notes = json.loads(manifest.read_text(encoding="utf-8"))
        if "LIMITED" in str(notes.get("notes") or ""):
            continue
        if arm.position and arm.position not in str(notes.get("notes") or ""):
            continue
        commits.add(str(notes["git"]["commit"]))
    return commits


class Rate(NamedTuple):
    correct: int
    decided: int
    undecided: int

    def show(self) -> str:
        if not self.decided:
            return f"{'---':>6}          0 decisi, {self.undecided} indecisi"
        p = self.correct / self.decided
        floor = math.sqrt(p * (1 - p) / self.decided)
        return (
            f"{p:>6.3f} +-{floor:.3f}  {self.correct:>3}/{self.decided:<3} decisi, "
            f"{self.undecided} indecisi"
        )


def rate(items: Iterable[Item], stratum: str, instrument: str) -> Rate:
    """Correct over decided, with not-scored items counted as undecided (D2)."""
    here = [i for i in items if i.stratum == stratum]
    outcomes = [i.correct.get(instrument) for i in here]
    decided = [o for o in outcomes if o is not None]
    return Rate(sum(1 for o in decided if o), len(decided), len(here) - len(decided))


def cost_line(items: Sequence[Item]) -> str:
    """Median and total generator spend, with the unknowns counted apart (D7)."""

    def summary(values: list[float | int | None], unit: str, scale: float = 1.0) -> str:
        known = [v / scale for v in values if v is not None]
        if not known:
            return f"{unit}: nessun valore"
        return (
            f"{unit} mediana {statistics.median(known):,.0f}, totale {sum(known):,.0f}"
            f" ({len(values) - len(known)} ignoti)"
        )

    return "; ".join(
        (
            summary([i.generator_prompt_tokens for i in items], "token prompt"),
            summary([i.generator_completion_tokens for i in items], "token output"),
            summary([i.latency_ms for i in items], "secondi", scale=1000.0),
            summary([i.judge_prompt_tokens for i in items], "token prompt del giudice"),
        )
    )


def print_arm_block(name: str, items: Sequence[Item], scope: str) -> None:
    failures = Counter((i.error or "").split(":")[0] for i in items if i.error)
    print(f"--- {name} [{scope}]: {len(items)} item, {sum(failures.values())} non scorati")
    if failures:
        print(f"    fallimenti: {dict(failures)}")
    print(f"    costo del generatore: {cost_line(items)}")
    for stratum in STRATA:
        for instrument in INSTRUMENTS:
            print(f"    {stratum:<22} {instrument:<9} {rate(items, stratum, instrument).show()}")


# ---------------------------------------------------------------------------
# D115: the criterion, fixed before the numbers
# ---------------------------------------------------------------------------

#: The one cell a verdict is read from, as in D100.
PRIMARY = ("fully_verifiable", "llm_judge")
BOOK_ORDER = "long_context/book_order"
RAG = "rag (D100 cell)"
CONTROL = "no retrieval"


def gap(a: tuple[int, int], b: tuple[int, int]) -> tuple[float, float] | None:
    """The difference of two proportions ``(successes, trials)`` and its combined
    binomial standard error, or ``None`` when either has no trials."""
    if not a[1] or not b[1]:
        return None
    pa, pb = a[0] / a[1], b[0] / b[1]
    return pa - pb, math.sqrt(pa * (1 - pa) / a[1] + pb * (1 - pb) / b[1])


def failures(items: Sequence[Item]) -> tuple[int, int]:
    return sum(1 for i in items if i.error), len(items)


def comparable(a: Sequence[Item], b: Sequence[Item]) -> str | None:
    """Why two arms' accuracies may not be compared, or ``None`` (D115).

    When one arm fails generation on clearly more items, its accuracy over the
    decided items is over a different, and plausibly easier, set.
    """
    found = gap(failures(a), failures(b))
    if found is not None and abs(found[0]) > 2 * found[1]:
        return (
            f"NON CONFRONTABILE: i tassi di fallimento differiscono di {found[0]:+.3f}, "
            f"oltre 2 errori standard combinati ({2 * found[1]:.3f})"
        )
    return None


def accuracy_gap(a: Sequence[Item], b: Sequence[Item]) -> tuple[float, float] | None:
    ra, rb = rate(a, *PRIMARY), rate(b, *PRIMARY)
    return gap((ra.correct, ra.decided), (rb.correct, rb.decided))


def competitive(long_context: Sequence[Item], rag: Sequence[Item]) -> str:
    """Criterion 1: not below RAG by more than two combined standard errors."""
    refusal = comparable(long_context, rag)
    found = accuracy_gap(long_context, rag)
    if refusal or found is None:
        return refusal or "INDECIDIBILE: nessun item deciso"
    difference, error = found
    word = "COMPETITIVO" if difference >= -2 * error else "NON COMPETITIVO"
    return (
        f"{word}: differenza {difference:+.3f}, soglia {-2 * error:+.3f}. Sotto "
        f"{2 * error:.3f} nessuna differenza e' rilevabile con questi campioni"
    )


def position_effect(moved: Sequence[Item], book: Sequence[Item]) -> str:
    """Criterion 2: a moved arrangement differs from book order by over 2 SE."""
    refusal = comparable(moved, book)
    found = accuracy_gap(moved, book)
    if refusal or found is None:
        return refusal or "INDECIDIBILE: nessun item deciso"
    difference, error = found
    word = "EFFETTO" if abs(difference) > 2 * error else "NESSUN EFFETTO"
    return f"{word}: differenza {difference:+.3f}, soglia +-{2 * error:.3f}"


def median_ratio(a: Sequence[Item], b: Sequence[Item], field: str) -> str:
    known_a = [getattr(i, field) for i in a if getattr(i, field) is not None]
    known_b = [getattr(i, field) for i in b if getattr(i, field) is not None]
    if not known_a or not known_b or not statistics.median(known_b):
        return f"{field}: non calcolabile"
    return f"{field} {statistics.median(known_a) / statistics.median(known_b):.2f}x"


def discordant(a: Sequence[Item], b: Sequence[Item]) -> tuple[int, int]:
    """Items decided in both: right only in ``a``, right only in ``b``. Described,
    never tested: D115 keeps the unpaired criterion D100 used."""
    by_id = {i.item_id: i for i in b if i.stratum == PRIMARY[0]}
    only_a = only_b = 0
    for item in (i for i in a if i.stratum == PRIMARY[0] and i.item_id in by_id):
        x, y = item.correct.get(PRIMARY[1]), by_id[item.item_id].correct.get(PRIMARY[1])
        only_a += int(x is True and y is False)
        only_b += int(x is False and y is True)
    return only_a, only_b


def print_verdicts(arms_items: Mapping[str, Sequence[Item]]) -> None:
    book, rag = arms_items[BOOK_ORDER], arms_items[RAG]
    print(f"\n=== VERDETTI D115 (item comuni; {PRIMARY[0]} / {PRIMARY[1]}) ===")
    print(f"1. ordine dei libri contro RAG: {competitive(book, rag)}")
    print(f"   discordanti (solo long context giusto, solo RAG giusto): {discordant(book, rag)}")
    for name in (n for n in arms_items if n.startswith("long_context/") and n != BOOK_ORDER):
        print(f"2. {name} contro ordine dei libri: {position_effect(arms_items[name], book)}")
    reference = accuracy_gap(book, arms_items[CONTROL])
    if reference is not None:
        print(
            f"   riferimento, ordine dei libri meno nessun retrieval: {reference[0]:+.3f} "
            f"(2 errori standard: {2 * reference[1]:.3f}); nessun verdetto"
        )
    for name in (n for n in arms_items if n.startswith("long_context/")):
        ratios = ", ".join(
            median_ratio(arms_items[name], rag, f)
            for f in ("generator_prompt_tokens", "latency_ms")
        )
        print(f"3. costo, {name} su RAG (mediane): {ratios}")
    for name, items in arms_items.items():
        failed, total = failures(items)
        print(f"4. fallimenti di generazione, {name}: {failed}/{total}")


def rows_for(name: str, items: Sequence[Item], scope: str) -> list[dict[str, Any]]:
    """One row per stratum and instrument, with the arm's costs beside it."""
    failed, total = failures(items)

    def median(field: str) -> float | None:
        known = [getattr(i, field) for i in items if getattr(i, field) is not None]
        return statistics.median(known) if known else None

    common = {
        "arm": name,
        "scope": scope,
        "items": total,
        "not_scored": failed,
        "median_generator_prompt_tokens": median("generator_prompt_tokens"),
        "median_generator_completion_tokens": median("generator_completion_tokens"),
        "median_latency_ms": median("latency_ms"),
        "median_judge_prompt_tokens": median("judge_prompt_tokens"),
    }
    return [
        common
        | {
            "stratum": stratum,
            "instrument": instrument,
            "correct": found.correct,
            "decided": found.decided,
            "undecided": found.undecided,
            "accuracy_over_decided": (found.correct / found.decided if found.decided else None),
        }
        for stratum in STRATA
        for instrument in INSTRUMENTS
        for found in (rate(items, stratum, instrument),)
    ]


def verdicts_payload(arms_items: Mapping[str, Sequence[Item]]) -> dict[str, Any]:
    """The D115 verdicts, in the words the report prints them in."""
    book, rag = arms_items[BOOK_ORDER], arms_items[RAG]
    moved = [n for n in arms_items if n.startswith("long_context/") and n != BOOK_ORDER]
    return {
        "criterion": "D115",
        "cell": {"stratum": PRIMARY[0], "instrument": PRIMARY[1]},
        "competitive_book_order_vs_rag": competitive(book, rag),
        "discordant_book_order_rag": discordant(book, rag),
        "position_effect": {n: position_effect(arms_items[n], book) for n in moved},
        "cost_ratio_vs_rag": {
            n: {
                f: median_ratio(arms_items[n], rag, f)
                for f in ("generator_prompt_tokens", "latency_ms")
            }
            for n in arms_items
            if n.startswith("long_context/")
        },
        "failures": {n: failures(items) for n, items in arms_items.items()},
    }


def write_run(
    out_root: Path,
    rows: Sequence[Mapping[str, Any]],
    verdicts: Mapping[str, Any],
    sources: Mapping[str, str],
    commit: str,
) -> Path:
    """The rows, the verdicts and a manifest naming what was read."""
    from linalg_rag.config import canonical_hash
    from linalg_rag.manifest import (
        MANIFEST_SCHEMA_VERSION,
        ResultsWriter,
        RunManifest,
        capture_environment,
        capture_git_state,
    )
    from linalg_rag.seeding import SeedState

    snapshot: dict[str, Any] = {
        "criterion": "D115",
        "primary_cell": list(PRIMARY),
        "arms": [arm.name for arm in arms()],
        "source_commit": commit,
        "checkpoint_digests": dict(sources),
    }
    manifest = RunManifest(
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
            "RQ4 read under D115's criterion, over the items all six arms share; "
            "the runs it reads are at " + commit
        ),
    )
    run_dir = out_root / EXPERIMENT_ID / manifest.run_id
    with ResultsWriter(run_dir, manifest) as writer:
        writer.write_csv("rq4_arms.csv", rows, columns=list(rows[0].keys()))
        writer.write_json("rq4_verdicts.json", dict(verdicts))
    return run_dir


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_arms(
    results: Path,
) -> tuple[dict[str, dict[str, Item]], dict[str, str], set[str]]:
    """Each arm's items, the digest of the checkpoint they came from, and the
    commits its runs name. A missing arm is named on stderr and left out."""
    loaded: dict[str, dict[str, Item]] = {}
    sources: dict[str, str] = {}
    commits: set[str] = set()
    for arm in arms():
        checkpoint = newest_checkpoint(results, arm)
        if checkpoint is None:
            print(f"MANCA: {arm.name} non ha un checkpoint sotto {results}", file=sys.stderr)
            continue
        loaded[arm.name] = read_checkpoint(checkpoint.read_text(encoding="utf-8").splitlines())
        sources[arm.name] = digest(checkpoint)
        commits |= commits_of(results, arm)
    return loaded, sources, commits


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=_ROOT / "results")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="write the rows, the verdicts and a manifest under this root",
    )
    return parser


def main(results: Path = _ROOT / "results", out: Path | None = None) -> int:
    loaded, sources, commits = load_arms(results)
    if len(loaded) < len(arms()):
        print("il report richiede tutti e sei i bracci (D113)", file=sys.stderr)
        return 2
    if len(commits) != 1:
        print(
            f"i bracci nominano {len(commits)} commit {sorted(commits)}: rifiuto (D113)",
            file=sys.stderr,
        )
        return 2

    common = set.intersection(*(set(items) for items in loaded.values()))
    print(f"commit {next(iter(commits))[:8]}; item comuni a tutti i bracci: {len(common)}")
    print("+- e' l'errore standard binomiale: un PAVIMENTO sull'incertezza.\n")
    for name, items in loaded.items():
        print_arm_block(name, [items[i] for i in sorted(common)], "item comuni")
    print()
    for name, items in loaded.items():
        if len(items) > len(common):
            print_arm_block(name, list(items.values()), "tutti i suoi item")
    shared = {name: [items[i] for i in sorted(common)] for name, items in loaded.items()}
    print_verdicts(shared)
    if out is not None:
        rows = [row for name, items in shared.items() for row in rows_for(name, items, "common")]
        rows += [
            row
            for name, items in loaded.items()
            if len(items) > len(common)
            for row in rows_for(name, list(items.values()), "all")
        ]
        run_dir = write_run(out, rows, verdicts_payload(shared), sources, next(iter(commits)))
        print(f"\nwrote {run_dir}")
    return 0


if __name__ == "__main__":
    _args = build_parser().parse_args()
    raise SystemExit(main(_args.results, _args.out))
