"""RQ2, read: does the loop help, and does letting the agent choose? (D121)

    python scripts/rq2_report.py
    python scripts/rq2_report.py --out results/rq2_report
    python scripts/rq2_report.py --probes

**Three arms** (D120): the control (one pass, retrieval at a fixed position,
`control.yaml` through `rq1_downstream.py`), the loop that verifies every step
(`config.yaml`) and the loop in which the agent chooses what is verified
(`agent_verifies.yaml`). Each of D120's three comparisons isolates one thing.

**The verdict is D121's, fixed before any run existed**: the judge on the
fully-verifiable stratum, as in D100 and D115. Not the CAS, because the CAS is
the loop's own signal, and a loop that regenerates until nothing is refuted
lowers refutations by construction, even just by formalising less (D114). The
CAS is printed beside it, with how much of each arm it decided, and gets no
verdict. The judge misses errors (RQ3), so it leans towards "no difference":
the direction a claim that the loop helps must survive.

**At the run's cap, then along the curve.** The verdict reads each item's last
attempt, which is what the system returns. The curve --- correctness and cost at
every smaller cap, from attempt ``min(cap, last)`` of the same trajectory (D117)
--- is printed and written without a verdict: among N+1 caps one clears two
standard errors by chance.

**Per item, from the checkpoints** (D64). The control's is read by
`scripts/rq4_report.py`'s reader, so two reports cannot disagree about an item;
the agentic arms write one line per item with every attempt. Comparisons are
made on the items all three arms scored, and each arm is also shown whole.

**Arms at different commits get no verdict** (D117 point A): the control is
re-run at the agentic arms' commit precisely so the loop is the only difference.

**`--probes` reads the probes, and prints no correctness at all.** D117 fixes the
caps from the probe on cost alone; a report that showed accuracy beside cost
while the caps are being chosen would let the accuracy choose them. So in this
mode only costs, stop reasons and the diagnostics of the two turns come out.

**Costs are the system's.** Cumulative tokens and wall-clock at the attempt read,
including the search and verify turns. The judge's cost, and in the third arm the
cost of measuring the steps the agent did not choose (D120), are printed apart:
they are measurement, not system.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import re
import statistics
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))


def _rq4() -> Any:
    """`scripts/rq4_report.py`, for its checkpoint reader, rates and refusals.

    By path rather than copied, as `rq5_report.py` does: two readers of one
    checkpoint format are two chances to disagree about an item.
    """
    path = _ROOT / "scripts" / "rq4_report.py"
    spec = importlib.util.spec_from_file_location("rq4_report", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rq4 = _rq4()

EXPERIMENT_ID = "rq2_report"
STRATA = rq4.STRATA
INSTRUMENTS = rq4.INSTRUMENTS
#: D121: the one cell a verdict is read from.
PRIMARY = ("fully_verifiable", "llm_judge")
#: Printed beside the primary, never with a verdict: the loop's own signal.
SECOND = ("fully_verifiable", "cas")

CONTROL = "control"
LOOP = "loop_verifies"
AGENT = "agent_verifies"


class Arm(NamedTuple):
    name: str
    #: Relative to `results/`. The agentic arms' names carry the caps.
    checkpoint_glob: str
    runs_dir: str
    agentic: bool


ARMS = (
    Arm(
        CONTROL,
        "rq1_downstream/rq2_fixed_pipeline_control/"
        ".checkpoint-*.size2048.k20.ctx28000.qreformulated.jsonl",
        "rq1_downstream/rq2_fixed_pipeline_control",
        agentic=False,
    ),
    Arm(
        LOOP,
        "rq2_agentic/rq2_agentic_verify_regenerate/.checkpoint-*.jsonl",
        "rq2_agentic/rq2_agentic_verify_regenerate",
        agentic=True,
    ),
    Arm(
        AGENT,
        "rq2_agentic/rq2_agentic_agent_verifies/.checkpoint-*.jsonl",
        "rq2_agentic/rq2_agentic_agent_verifies",
        agentic=True,
    ),
)

#: D120's three comparisons: (arm, against, what the difference measures).
COMPARISONS = (
    (LOOP, CONTROL, "l'effetto del ciclo"),
    (AGENT, LOOP, "l'effetto di lasciar decidere all'agente che cosa verificare"),
    (AGENT, CONTROL, "la configurazione agentica intera"),
)

_CAPS = re.compile(r"\.regen(\d+)\.search(\d+)")
#: The config hash prefix both runners put in a checkpoint's name.
_HASH = re.compile(r"^\.checkpoint-([^.]+)\.")


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def checkpoint_for(results: Path, arm: Arm, *, probes: bool) -> Path | None:
    """The newest checkpoint of the arm: of a probe with `probes`, of a run without."""
    found = [
        path
        for path in results.glob(arm.checkpoint_glob)
        if not arm.agentic or path.name.endswith(".probe.jsonl") == probes
    ]
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


def caps_of(checkpoint: Path) -> tuple[int, int] | None:
    """`(max_regenerations, max_searches)` from the checkpoint's name, or None."""
    found = _CAPS.search(checkpoint.name)
    return (int(found.group(1)), int(found.group(2))) if found else None


def read_agentic(lines: Iterable[str]) -> dict[str, dict[str, Any]]:
    """One scored item per line, every attempt in it; a later line replaces one."""
    items: dict[str, dict[str, Any]] = {}
    for line in lines:
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
            items[str(payload["item_id"])] = payload
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
    return items


def at_cap(scored: Mapping[str, Any], cap: int | None) -> Any:
    """The item as a run capped at `cap` would have returned it; `None` is the last.

    Attempt ``min(cap, last)``, the truncation property of D117. The cost is the
    cumulative one at that attempt, which is what the capped system would have
    spent; the judge's cost is that attempt's judgement.
    """
    last = len(scored["records"]) - 1
    index = last if cap is None else min(cap, last)
    result = scored["results"][index]
    attempt = scored["attempts"][index]
    return rq4.Item(
        item_id=str(scored["item_id"]),
        stratum=str(result["stratum"]),
        error=result.get("error"),
        correct={str(r["instrument"]): r.get("correct") for r in scored["records"][index]},
        generator_prompt_tokens=attempt.get("prompt_tokens"),
        generator_completion_tokens=attempt.get("completion_tokens"),
        latency_ms=attempt.get("latency_ms"),
        judge_prompt_tokens=result.get("judge_prompt_tokens"),
    )


def commits_of(results: Path, arm: Arm, checkpoint: Path, *, probes: bool) -> set[str]:
    """Commits named by the manifests of the runs that wrote `checkpoint`.

    Only those: same config hash as the checkpoint's name, and for an agentic arm
    the same caps. A directory also holds earlier runs --- a first probe at
    another commit, a run at other caps --- and counting their commits refused a
    verdict for a difference that was not in the data read. Probes only with
    `probes`; never a limited run.
    """
    found = _HASH.search(checkpoint.name)
    config_hash = found.group(1) if found else None
    caps = caps_of(checkpoint) if arm.agentic else None
    commits: set[str] = set()
    for manifest in (results / arm.runs_dir).glob("*/run_manifest.json"):
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        notes = str(payload.get("notes") or "")
        if "LIMITED" in notes:
            continue
        if arm.agentic and ("PROBE" in notes) != probes:
            continue
        if config_hash is None or not str(payload.get("config_hash", "")).startswith(config_hash):
            continue
        if caps is not None and f"caps regen {caps[0]}, searches {caps[1]}/pass" not in notes:
            continue
        commits.add(str(payload["git"]["commit"]))
    return commits


class Loaded(NamedTuple):
    """What was read for one arm."""

    #: The item as the arm returned it (its last attempt), in rq4's shape.
    items: dict[str, Any]
    #: The agentic arms' full records, every attempt; empty for the control.
    scored: dict[str, dict[str, Any]]
    checkpoint: Path
    digest: str
    commits: set[str]
    caps: tuple[int, int] | None


def load(results: Path, *, probes: bool) -> dict[str, Loaded]:
    loaded: dict[str, Loaded] = {}
    for arm in ARMS:
        checkpoint = checkpoint_for(results, arm, probes=probes)
        if checkpoint is None:
            continue
        text = checkpoint.read_text(encoding="utf-8")
        scored = read_agentic(text.splitlines()) if arm.agentic else {}
        items = (
            {i: at_cap(s, None) for i, s in scored.items()}
            if arm.agentic
            else rq4.read_checkpoint(text.splitlines())
        )
        loaded[arm.name] = Loaded(
            items=items,
            scored=scored,
            checkpoint=checkpoint,
            digest=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            commits=commits_of(results, arm, checkpoint, probes=probes),
            caps=caps_of(checkpoint) if arm.agentic else None,
        )
    return loaded


# ---------------------------------------------------------------------------
# D121: the criterion, fixed before the runs
# ---------------------------------------------------------------------------


def verdict(arm: Sequence[Any], against: Sequence[Any]) -> str:
    """D121: judge, fully verifiable, a difference beyond two combined standard errors.

    Refused, as in D115, when the failure rates differ beyond two standard
    errors: an arm that fails more is scored over a different set of items.
    """
    refusal = rq4.comparable(arm, against)
    if refusal is not None:
        return str(refusal)
    a, b = rq4.rate(arm, *PRIMARY), rq4.rate(against, *PRIMARY)
    found = rq4.gap((a.correct, a.decided), (b.correct, b.decided))
    if found is None:
        return "INDECIDIBILE: nessun item deciso dal giudice in uno dei due bracci"
    difference, error = found
    if difference > 2 * error:
        word = "MIGLIORA"
    elif difference < -2 * error:
        word = "PEGGIORA"
    else:
        word = "NESSUNA DIFFERENZA RILEVABILE"
    return f"{word}: differenza {difference:+.3f}, soglia +-{2 * error:.3f}"


def refuse_verdicts(loaded: Mapping[str, Loaded]) -> str | None:
    """Why no verdict may be printed at all, or None."""
    missing = [arm.name for arm in ARMS if arm.name not in loaded]
    if missing:
        return f"mancano i bracci {missing}"
    commits = {c for arm in loaded.values() for c in arm.commits}
    if len(commits) != 1:
        return f"i tre bracci nominano {len(commits)} commit {sorted(commits)} (D117, punto A)"
    return None


def common_items(loaded: Mapping[str, Loaded]) -> list[str]:
    return sorted(set.intersection(*(set(arm.items) for arm in loaded.values())))


# ---------------------------------------------------------------------------
# What is printed beside the verdict
# ---------------------------------------------------------------------------


def cas_coverage(items: Sequence[Any], stratum: str = SECOND[0]) -> tuple[int, int]:
    """Items of the stratum on which the CAS decided anything, of those scored."""
    found = rq4.rate(items, stratum, "cas")
    return found.decided, found.decided + found.undecided


def _median(values: Iterable[float | int | None]) -> float | None:
    known = [v for v in values if v is not None]
    return statistics.median(known) if known else None


def curve(scored: Mapping[str, Mapping[str, Any]], max_cap: int) -> list[dict[str, Any]]:
    """Correctness and cost at every cap from 0 to `max_cap` (D117). No verdict."""
    rows = []
    for cap in range(max_cap + 1):
        items = [at_cap(s, cap) for s in scored.values()]
        row: dict[str, Any] = {
            "cap": cap,
            "items": len(items),
            "still_running": sum(1 for s in scored.values() if len(s["records"]) > cap + 1),
            "median_prompt_tokens": _median(i.generator_prompt_tokens for i in items),
            "median_completion_tokens": _median(i.generator_completion_tokens for i in items),
            "median_latency_s": _median(
                i.latency_ms / 1000.0 if i.latency_ms is not None else None for i in items
            ),
        }
        for stratum in STRATA:
            for instrument in INSTRUMENTS:
                found = rq4.rate(items, stratum, instrument)
                row[f"{stratum}/{instrument}"] = [found.correct, found.decided, found.undecided]
        rows.append(row)
    return rows


def diagnostics(scored: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """How the loop ran: stops, attempts, the two turns, and what went unmeasured.

    Everything here is cost or behaviour, never correctness, so `--probes` can
    print it. `measured_refuted_final` is the third arm's own result (D120): the
    errors, in the solution the system returned, in steps the agent did not
    choose to verify.
    """
    rows = [a for s in scored.values() for a in s["attempts"]]
    last = [s["attempts"][-1] for s in scored.values()]

    def total(field: str) -> int:
        return sum(int(a.get(field) or 0) for a in rows)

    def spent(field: str) -> int | None:
        # Summed over the attempts that report it; an unscored item has no
        # measurement at all, and one missing value must not hide the others
        # (D7). `None` only where nothing reports it: the arm that verifies all.
        known = [int(a[field]) for a in rows if a.get(field) is not None]
        return sum(known) if known else None

    return {
        "items": len(scored),
        "stop_reasons": dict(Counter(str(a.get("stop_reason")) for a in last)),
        "attempts_per_item": dict(
            sorted(Counter(len(s["attempts"]) for s in scored.values()).items())
        ),
        "searches": total("searches"),
        "passes_without_a_search": sum(
            1 for a in rows if a.get("search_stopped_by") and not a.get("searches")
        ),
        "search_malformed": total("malformed_actions"),
        "context_dropped": total("dropped"),
        "verify_turns": sum(1 for a in rows if a.get("verify_stopped_by")),
        "verify_malformed": total("verify_malformed"),
        "passes_choosing_nothing": sum(
            1 for a in rows if a.get("verify_stopped_by") in ("done", "malformed")
        ),
        "steps_chosen": sum(
            len(str(a.get("chosen_steps") or "").split(",")) for a in rows if a.get("chosen_steps")
        ),
        "steps_measured_final": sum(
            len(str(a.get("measured_steps")).split(",")) for a in last if a.get("measured_steps")
        ),
        "measured_refuted_final": sum(int(a.get("measured_refuted") or 0) for a in last),
        "items_with_unseen_refutation": sum(1 for a in last if a.get("measured_refuted")),
        "measurement_prompt_tokens": spent("measurement_prompt_tokens"),
        "measurement_unknown": sum(1 for a in rows if a.get("measurement_prompt_tokens") is None),
    }


def cost_ratios(arm: Sequence[Any], against: Sequence[Any]) -> str:
    """Median ratios, with no threshold: RQ2 reports what the loop costs."""
    return "; ".join(
        rq4.median_ratio(arm, against, field)
        for field in ("generator_prompt_tokens", "generator_completion_tokens", "latency_ms")
    )


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------


def print_arm(name: str, arm: Loaded, *, probes: bool) -> None:
    items = list(arm.items.values())
    caps = f", tetti regen {arm.caps[0]} ricerche {arm.caps[1]}" if arm.caps else ""
    commits = sorted(c[:8] for c in arm.commits)
    print(f"=== {name}: {arm.checkpoint.name}{caps}; commit {commits}")
    failed, total = rq4.failures(items)
    print(f"    {total} item, {failed} non scorati")
    print(f"    costo del sistema: {rq4.cost_line(items)}")
    if arm.scored:
        for key, value in diagnostics(arm.scored).items():
            print(f"    {key}: {value}")
    if probes:
        return
    for stratum in STRATA:
        for instrument in INSTRUMENTS:
            print(
                f"    {stratum:<22} {instrument:<9} {rq4.rate(items, stratum, instrument).show()}"
            )
    decided, scored = cas_coverage(items)
    print(f"    copertura del CAS, {SECOND[0]}: {decided}/{scored} item decisi")


def print_curve(name: str, arm: Loaded) -> None:
    if arm.caps is None:
        return
    print(f"\n--- {name}: la curva per tetto, senza verdetto (D117)")
    for row in curve(arm.scored, arm.caps[0]):
        judge = row["/".join(PRIMARY)]
        cas = row["/".join(SECOND)]
        print(
            f"    tetto {row['cap']}: giudice {judge[0]}/{judge[1]}, CAS {cas[0]}/{cas[1]} "
            f"({cas[2]} indecisi); ancora in corsa {row['still_running']}; "
            f"mediane: prompt {row['median_prompt_tokens']}, secondi {row['median_latency_s']}"
        )


def print_verdicts(loaded: Mapping[str, Loaded]) -> dict[str, Any]:
    print(f"\n=== VERDETTI D121 ({PRIMARY[0]} / {PRIMARY[1]}, item comuni ai tre bracci) ===")
    refusal = refuse_verdicts(loaded)
    if refusal is not None:
        print(f"NESSUN VERDETTO: {refusal}")
        return {"refused": refusal}
    common = common_items(loaded)
    shared = {name: [arm.items[i] for i in common] for name, arm in loaded.items()}
    print(f"item comuni: {len(common)}")
    found: dict[str, Any] = {"common_items": len(common), "comparisons": []}
    for arm, against, meaning in COMPARISONS:
        line = verdict(shared[arm], shared[against])
        second = [rq4.rate(shared[n], *SECOND) for n in (arm, against)]
        coverage = [cas_coverage(shared[n]) for n in (arm, against)]
        print(f"{arm} contro {against} ({meaning}):")
        print(f"    {line}")
        print(
            f"    CAS, senza verdetto: {second[0].correct}/{second[0].decided} contro "
            f"{second[1].correct}/{second[1].decided}; copertura "
            f"{coverage[0][0]}/{coverage[0][1]} contro {coverage[1][0]}/{coverage[1][1]}"
        )
        print(f"    costo, rapporto delle mediane: {cost_ratios(shared[arm], shared[against])}")
        found["comparisons"].append(
            {"arm": arm, "against": against, "measures": meaning, "verdict": line}
        )
    return found


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


COMMON_COLUMNS = (
    "arm",
    "items",
    "not_scored",
    "stratum",
    "instrument",
    "correct",
    "decided",
    "undecided",
    "accuracy_over_decided",
    "median_prompt_tokens",
    "median_completion_tokens",
    "median_latency_ms",
)


def common_rows(loaded: Mapping[str, Loaded]) -> list[dict[str, Any]]:
    """What the chapter's table reads: each arm at the attempt it returned, on the
    items every arm present scored, per stratum and instrument, with its costs.

    The verdicts are read on exactly these items, so the table and the verdict
    cannot describe two different sets.
    """
    if not loaded:
        return []
    common = common_items(loaded)
    rows = []
    for name, arm in loaded.items():
        items = [arm.items[i] for i in common]
        failed, total = rq4.failures(items)
        costs = {
            "median_prompt_tokens": _median(i.generator_prompt_tokens for i in items),
            "median_completion_tokens": _median(i.generator_completion_tokens for i in items),
            "median_latency_ms": _median(i.latency_ms for i in items),
        }
        for stratum in STRATA:
            for instrument in INSTRUMENTS:
                found = rq4.rate(items, stratum, instrument)
                rows.append(
                    {
                        "arm": name,
                        "items": total,
                        "not_scored": failed,
                        "stratum": stratum,
                        "instrument": instrument,
                        "correct": found.correct,
                        "decided": found.decided,
                        "undecided": found.undecided,
                        "accuracy_over_decided": (
                            found.correct / found.decided if found.decided else None
                        ),
                        **costs,
                    }
                )
    return rows


def rows_for(name: str, loaded: Loaded) -> list[dict[str, Any]]:
    """One row per (cap, stratum, instrument); the control has only its one pass."""
    if loaded.caps is None:
        items = list(loaded.items.values())
        table = [{"cap": None, **_counts(items)}]
    else:
        table = [
            {"cap": cap, **_counts([at_cap(s, cap) for s in loaded.scored.values()])}
            for cap in range(loaded.caps[0] + 1)
        ]
    return [
        {"arm": name, "cap": entry["cap"], "stratum": s, "instrument": i, **entry[(s, i)]}
        for entry in table
        for s in STRATA
        for i in INSTRUMENTS
    ]


def _counts(items: Sequence[Any]) -> dict[Any, Any]:
    out: dict[Any, Any] = {}
    for stratum in STRATA:
        for instrument in INSTRUMENTS:
            found = rq4.rate(items, stratum, instrument)
            out[(stratum, instrument)] = {
                "correct": found.correct,
                "decided": found.decided,
                "undecided": found.undecided,
            }
    return out


def write_run(out_root: Path, loaded: Mapping[str, Loaded], verdicts: Mapping[str, Any]) -> Path:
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
        "criterion": "D121",
        "primary_cell": list(PRIMARY),
        "arms": [arm.name for arm in ARMS],
        "checkpoint_digests": {name: arm.digest for name, arm in loaded.items()},
    }
    manifest = RunManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        run_id=f"{EXPERIMENT_ID}-{canonical_hash(snapshot)[:12]}",
        created_at=dt.datetime.now(dt.UTC).isoformat(),
        experiment_id=EXPERIMENT_ID,
        research_question="rq2",
        config_hash=canonical_hash(snapshot),
        config_snapshot=snapshot,
        git=capture_git_state(),
        environment=capture_environment(),
        seeds=SeedState(seed=0),
    )
    rows = [row for name, arm in loaded.items() for row in rows_for(name, arm)]
    with ResultsWriter(out_root / manifest.run_id, manifest) as writer:
        writer.write_csv("rq2_arms.csv", rows, tuple(rows[0]) if rows else ())
        writer.write_csv("rq2_common.csv", common_rows(loaded), COMMON_COLUMNS)
        writer.write_json(
            "rq2_verdicts.json",
            dict(verdicts)
            | {
                "commits": {name: sorted(arm.commits) for name, arm in loaded.items()},
                "caps": {name: arm.caps for name, arm in loaded.items()},
                "diagnostics": {
                    name: diagnostics(arm.scored) for name, arm in loaded.items() if arm.scored
                },
                "curves": {
                    name: curve(arm.scored, arm.caps[0])
                    for name, arm in loaded.items()
                    if arm.caps is not None
                },
            },
        )
        run_dir: Path = writer.run_dir
    return run_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=_ROOT / "results")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--probes",
        action="store_true",
        help="read the probes: costs and diagnostics only, no correctness (D117)",
    )
    args = parser.parse_args(argv)
    loaded = load(args.results, probes=args.probes)
    if not loaded:
        print("nessun braccio di RQ2 ha un checkpoint sotto results/", file=sys.stderr)
        return 2
    if args.probes:
        print("SONDE: NESSUNA CIFRA E' RIPORTABILE, e la correttezza non si stampa (D117).\n")
    else:
        print("+- e' l'errore standard binomiale: un PAVIMENTO sull'incertezza.\n")
    for name, arm in loaded.items():
        print_arm(name, arm, probes=args.probes)
        print()
    if args.probes:
        return 0
    for name, arm in loaded.items():
        print_curve(name, arm)
    verdicts = print_verdicts(loaded)
    if args.out is not None:
        run_dir = write_run(args.out, loaded, verdicts)
        print(f"\nscritto {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
