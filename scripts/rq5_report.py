"""RQ5, read: do the grounding and verification layers narrow the gap between models? (D116)

    python scripts/rq5_report.py
    python scripts/rq5_report.py --out results/rq5_report

**Six arms** (D111): three generators --- the smaller open-weight model, the
open-weight reference, the commercial model --- each without retrieval and with
retrieval in D100's cell. The judge, the prompt, the verifier and the items are
the same in all six, so a difference between two of them is a difference of
generator.

**The verdict is D116's, and there is one of it.** The primary cell was fixed
before any of these arms existed: the CAS, the fully-verifiable stratum, the
smaller open model against the commercial one. Everything else --- the other
pairs, strata and instruments --- is printed without a verdict, because among
eighteen comparisons something clears two standard errors by chance.

**The quantity** is a difference of differences: the gap between the two models
without the layers minus the gap with them. The report asks D116's first question
first: if there is no gap without the layers, there is nothing to compensate, and
that is the answer rather than a compensation.

**Per item, from the checkpoints** (D64), read by `scripts/rq4_report.py`'s own
reader so that two reports cannot disagree about what an item's outcome was.
Correctness is over decided items, with the denominator beside every rate and the
binomial standard error as a floor on the uncertainty; an undecided outcome is
never folded into wrong (D2).

**Coverage is printed beside every rate**, because a model that formalises less
is scored on a different subset: the share of items the CAS decided, per arm, and
the second reading of the primary cell over the items decided in all four of its
arms. Step-level coverage is not comparable across conditions --- the runner
writes `steps_*.csv` and the downstream script does not --- so it is not reported
here (D116).

**The verification layer gets no verdict** (D116): in the fixed pipeline the CAS
does not correct, and counting the errors it failed to flag would need a
step-level ground truth that these arms do not have (D24).

**Arms at different commits do not produce a verdict --- unless the commits
differ only where no other arm goes** (D111, D126). The four arms of a comparison
must run the same code. They used to have to name one commit; since the
commercial arm moved to OpenRouter on a branch cut from the commit the other
arms ran at, the report asks git instead: two commits are comparable when
`git diff` between them touches only `COMPARABLE_FILES` and the `docs/` and
`tests/` trees, and the files that differ are printed beside the verdict. An
unknown commit, a git that does not answer, or one file outside the list: no
verdict, as before. The same refusal reaches the file `--out` writes, which it
used not to: the printed report refused and the JSON carried a verdict.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import math
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from itertools import combinations
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))


def _rq4() -> Any:
    """`scripts/rq4_report.py`, imported for its checkpoint reader and rates.

    By path rather than copied: two readers of one checkpoint format are two
    chances to disagree about which line wins for an item, and that disagreement
    would be invisible --- both reports would print a number.
    """
    path = _ROOT / "scripts" / "rq4_report.py"
    spec = importlib.util.spec_from_file_location("rq4_report", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rq4 = _rq4()

EXPERIMENT_ID = "rq5_report"
STRATA = ("fully_verifiable", "partially_verifiable", "not_verifiable")
INSTRUMENTS = ("cas", "llm_judge")
#: `qwen3` is the top-tier open-weight model of D131, added after D116's criterion
#: was fixed: it enters as a described pair, never as the primary cell.
MODELS = ("small_open", "nemotron", "commercial", "qwen3")
CONDITIONS = ("no_retrieval", "retrieval")
#: D116's primary cell and pair: the CAS because it is the only instrument
#: independent of every generator, the stratum because it is where it certifies,
#: the pair because Chapter 2 supports a gap between those two tiers.
PRIMARY_STRATUM = "fully_verifiable"
PRIMARY_INSTRUMENT = "cas"
PRIMARY_PAIR = ("commercial", "small_open")
#: D131: the pair Qwen enters as, read like the primary cell and never given a
#: verdict. Declared before its runs.
DESCRIBED_PAIRS = (("commercial", "qwen3"),)

#: The condition's checkpoint lives where its runner puts it: the RQ5 procedure
#: under the experiment id, `rq1_downstream.py` under its own directory and with
#: the cell in the name (D100).
GLOBS = {
    "no_retrieval": "rq5_{model}_no_retrieval/.checkpoint-*.jsonl",
    "retrieval": (
        "rq1_downstream/rq5_{model}_retrieval/"
        ".checkpoint-*.size2048.k20.ctx28000.qreformulated.jsonl"
    ),
}
RUNS_DIRS = {
    "no_retrieval": "rq5_{model}_no_retrieval",
    "retrieval": "rq1_downstream/rq5_{model}_retrieval",
}


def arms() -> list[Any]:
    return [
        rq4.Arm(
            name=f"{model}/{condition}",
            checkpoint_glob=GLOBS[condition].format(model=model),
            runs_dir=RUNS_DIRS[condition].format(model=model),
        )
        for model in MODELS
        for condition in CONDITIONS
    ]


def load_arms(
    results: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, str], dict[str, set[str]]]:
    """Every arm that has a checkpoint, its digest, and the commits it names."""
    loaded: dict[str, dict[str, Any]] = {}
    digests: dict[str, str] = {}
    commits: dict[str, set[str]] = {}
    for arm in arms():
        checkpoint = rq4.newest_checkpoint(results, arm)
        if checkpoint is None:
            continue
        text = checkpoint.read_text(encoding="utf-8")
        loaded[arm.name] = rq4.read_checkpoint(text.splitlines())
        digests[arm.name] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        commits[arm.name] = rq4.commits_of(results, arm)
    return loaded, digests, commits


def cell(
    items: Sequence[Any], stratum: str, instrument: str, failures_wrong: bool = False
) -> tuple[int, int]:
    """Correct over decided; with `failures_wrong`, a failed generation is a wrong answer.

    The default is D116's reading: an item with no solution is undecided, not
    wrong (D2), and leaves the denominator. The other reading is the sensitivity
    analysis of 2026-09-27: the least favourable treatment of the arm that fails.
    """
    found = rq4.rate(items, stratum, instrument)
    if not failures_wrong:
        return found.correct, found.decided
    failed = sum(1 for item in items if item.stratum == stratum and item.error)
    return found.correct, found.decided + failed


def difference_in_differences(
    arms_items: Mapping[str, Sequence[Any]],
    pair: tuple[str, str],
    stratum: str,
    instrument: str,
    failures_wrong: bool = False,
) -> dict[str, Any] | None:
    """`G0`, `G1` and `D = G0 - G1`, each with its combined binomial error.

    The error ignores that the arms scored the same items. Ignoring a positive
    correlation widens the interval, so the criterion errs towards "nothing
    visible" --- which is the direction a claim of compensation must survive.
    """
    commercial, open_weight = pair
    counts = {
        condition: {
            side: cell(arms_items[f"{side}/{condition}"], stratum, instrument, failures_wrong)
            for side in pair
        }
        for condition in CONDITIONS
        if all(f"{side}/{condition}" in arms_items for side in pair)
    }
    if len(counts) != len(CONDITIONS):
        return None
    gaps = {}
    for condition, sides in counts.items():
        found = rq4.gap(sides[commercial], sides[open_weight])
        if found is None:
            return None
        gaps[condition] = found
    variance = 0.0
    for sides in counts.values():
        for correct, decided in sides.values():
            if not decided:
                return None
            p = correct / decided
            variance += p * (1 - p) / decided
    return {
        "g0": gaps["no_retrieval"],
        "g1": gaps["retrieval"],
        "d": gaps["no_retrieval"][0] - gaps["retrieval"][0],
        "d_se": math.sqrt(variance),
        "counts": {c: {s: list(v) for s, v in sides.items()} for c, sides in counts.items()},
    }


#: The two bounds of the sensitivity analysis (2026-09-27, after the results were
#: read, and declared so in D116). D116 refused its verdict because the two
#: models fail at different rates and it did not choose how to treat a failure.
#: These are the two extreme choices: the failures leave the denominator, which
#: favours the arm that fails more, or they count as wrong answers, which is the
#: least favourable treatment of it. Any other treatment lies between the two, so
#: a reading on which both agree does not depend on the choice. They sit BESIDE
#: the refused verdict and never replace it.
SENSITIVITY_READINGS = (
    ("failures_excluded", False),
    ("failures_as_wrong", True),
)


def sensitivity(
    arms_items: Mapping[str, Sequence[Any]], pair: tuple[str, str] = PRIMARY_PAIR
) -> list[dict[str, Any]]:
    """One pair on the primary stratum, both instruments, both bounds."""
    rows = []
    for instrument in INSTRUMENTS:
        for reading, failures_wrong in SENSITIVITY_READINGS:
            found = difference_in_differences(
                arms_items, pair, PRIMARY_STRATUM, instrument, failures_wrong
            )
            if found is None:
                continue
            rows.append(
                {
                    "instrument": instrument,
                    "reading": reading,
                    "g0": found["g0"][0],
                    "g0_se": found["g0"][1],
                    "g1": found["g1"][0],
                    "g1_se": found["g1"][1],
                    "d": found["d"],
                    "d_se": found["d_se"],
                    "reading_of_d": verdict(found).split(":")[0],
                    "counts": found["counts"],
                }
            )
    return rows


def verdict(found: Mapping[str, Any] | None) -> str:
    """D116, in the order its questions are asked."""
    if found is None:
        return "NESSUN VERDETTO: una delle quattro celle non ha item decisi"
    g0, g0_se = found["g0"]
    if abs(g0) <= 2 * g0_se:
        return (
            f"NESSUN DIVARIO SENZA GLI STRATI: {g0:+.3f} +-{g0_se:.3f}, entro due errori "
            "standard. La compensazione non si valuta, e questo non e' una compensazione riuscita."
        )
    d, d_se = found["d"], found["d_se"]
    if d > 2 * d_se:
        return f"IL DIVARIO SI RIDUCE: D = {d:+.3f} +-{d_se:.3f}, oltre due errori standard"
    if d < -2 * d_se:
        return f"IL DIVARIO SI ALLARGA: D = {d:+.3f} +-{d_se:.3f}, oltre due errori standard"
    return (
        f"NESSUNA DIFFERENZA RILEVABILE: D = {d:+.3f} +-{d_se:.3f}, entro due errori standard. "
        "Non e' 'nessuna differenza'."
    )


def not_comparable(arms_items: Mapping[str, Sequence[Any]], pair: tuple[str, str]) -> str | None:
    """Why the pair's rates may not be compared, or ``None``.

    A generator whose solutions fail or are truncated more often is scored over a
    different, and plausibly easier, set of items --- the rate moves without the
    model being better. `rq4_report.comparable` asks it of one pair of arms; here
    it is asked inside each condition, because the comparison D116 makes is
    between the two models under the same condition.

    Added 2026-09-16, after Llama's arm with retrieval came back with 33 items not
    scored against Nemotron's 10, and before any accuracy of the primary pair
    existed. It refuses a verdict rather than correcting a rate: what the right
    correction would be is not a thing to decide from one run.
    """
    for condition in CONDITIONS:
        names = [f"{side}/{condition}" for side in pair]
        if not all(name in arms_items for name in names):
            continue
        refusal = rq4.comparable(arms_items[names[0]], arms_items[names[1]])
        if refusal is not None:
            return f"{refusal} ({condition}: {names[0]} contro {names[1]})"
    return None


def coverage(items: Sequence[Any]) -> str:
    """How much of the arm the CAS decided at all, per stratum (D116)."""
    parts = []
    for stratum in STRATA:
        found = rq4.rate(items, stratum, PRIMARY_INSTRUMENT)
        total = found.decided + found.undecided
        share = f"{found.decided / total:.2f}" if total else "---"
        parts.append(f"{stratum}: {share} ({found.decided}/{total})")
    return "  copertura CAS  " + "; ".join(parts)


def print_arm_block(name: str, items: Sequence[Any], scope: str) -> None:
    failed, total = rq4.failures(items)
    print(f"{name}  [{scope}]  {total} item, {failed} non scorati")
    for stratum in STRATA:
        for instrument in INSTRUMENTS:
            print(f"  {stratum:<22} {instrument:<10} {rq4.rate(items, stratum, instrument).show()}")
    print(coverage(items))
    print()


#: D126. The files two arms' commits may differ in and still be compared: the
#: commercial arm's two configs, the backend field it needs (held byte for byte
#: against the old module by `tests/test_chat_backend_request_fields.py`), and
#: this reader. Anything else --- a prompt, the harness, the verifier --- is code
#: a run goes through, and a difference there is a different experiment.
COMPARABLE_FILES = frozenset(
    {
        "experiments/rq5_open_vs_commercial/commercial_no_retrieval.yaml",
        "experiments/rq5_open_vs_commercial/commercial_retrieval.yaml",
        # D131: the top-tier open arm, added on a branch from 4c94951.
        "experiments/rq5_open_vs_commercial/qwen3_no_retrieval.yaml",
        "experiments/rq5_open_vs_commercial/qwen3_retrieval.yaml",
        # D132: the open arms re-run with the step cap at 60, from a branch of
        # 8def9c2. The generator gains `max_steps` (default 20, unchanged for
        # every config that does not name it) and Llama's two configs name it.
        "experiments/rq5_open_vs_commercial/small_open_no_retrieval.yaml",
        "experiments/rq5_open_vs_commercial/small_open_retrieval.yaml",
        "src/linalg_rag/generation/prompted.py",
        "src/linalg_rag/models/chat_backend.py",
        "scripts/rq5_report.py",
    }
)
#: Trees no run executes: prose and the checks on the code.
COMPARABLE_TREES = ("docs/", "tests/")


def changed_files(first: str, second: str) -> list[str] | None:
    """The paths `git diff` reports between two commits, or `None` if git cannot say."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(_ROOT), "diff", "--name-only", first, second],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    return [line for line in completed.stdout.splitlines() if line]


def comparable(path: str) -> bool:
    return path in COMPARABLE_FILES or path.startswith(COMPARABLE_TREES)


def commits_refusal(
    involved: set[str],
    changed: Callable[[str, str], list[str] | None] = changed_files,
) -> tuple[str | None, list[str]]:
    """Why the commits of a comparison cannot be compared, and what differs.

    `(None, [])` for one commit; `(None, files)` for several that differ only in
    comparable files; `(reason, files)` otherwise. Every pair is asked, not only
    each commit against one reference: with three commits A, B, C, A-B and A-C can
    each be clean while B-C is not, when the two branches changed the same code.
    """
    if len(involved) <= 1:
        return None, []
    files: set[str] = set()
    for first, second in combinations(sorted(involved), 2):
        diff = changed(first, second)
        if diff is None:
            return (
                f"git non sa confrontare {first[:8]} e {second[:8]}: commit assente dal "
                "clone, o git non risponde (D126)",
                [],
            )
        files.update(diff)
    # The code first: `src/` is what a run executes, and it is what a reader of
    # the refusal needs to see before a README.
    outside = sorted(
        (path for path in files if not comparable(path)),
        key=lambda path: (not path.startswith("src/"), path),
    )
    if outside:
        shown = ", ".join(outside[:5]) + (" ..." if len(outside) > 5 else "")
        return (
            f"i {len(involved)} commit differiscono anche in {len(outside)} file fuori "
            f"dall'elenco di D126: {shown} (D111, D126)",
            sorted(files),
        )
    return None, sorted(files)


def primary_refusal(
    arms_items: Mapping[str, Sequence[Any]], commits: Mapping[str, set[str]]
) -> tuple[str | None, list[str]]:
    """Why the primary cell gets no verdict, or `None`; and the files that differ.

    One function for the printed report and the written file, so the two cannot
    disagree again.
    """
    named = [f"{side}/{condition}" for side in PRIMARY_PAIR for condition in CONDITIONS]
    missing = [n for n in named if n not in arms_items]
    if missing:
        return f"mancano i bracci {missing}", []
    involved = {c for n in named if n in commits for c in commits[n]}
    reason, files = commits_refusal(involved)
    if reason is not None:
        return reason, files
    return not_comparable(arms_items, PRIMARY_PAIR), files


def print_comparisons(
    arms_items: Mapping[str, Sequence[Any]], commits: Mapping[str, set[str]]
) -> None:
    print(
        "=== D116, cella primaria: CAS, pienamente verificabile, "
        f"{PRIMARY_PAIR[0]} contro {PRIMARY_PAIR[1]} ==="
    )
    refusal, files = primary_refusal(arms_items, commits)
    if files:
        print(f"  commit diversi fra i bracci; differiscono in {len(files)} file (D126):")
        for path in files:
            print(f"    {'ammesso ' if comparable(path) else 'ESCLUSO '} {path}")
    if refusal is not None:
        print(f"NESSUN VERDETTO --- {refusal}")
    else:
        found = difference_in_differences(
            arms_items, PRIMARY_PAIR, PRIMARY_STRATUM, PRIMARY_INSTRUMENT
        )
        if found is not None:
            print(f"  senza strati G0 = {found['g0'][0]:+.3f} +-{found['g0'][1]:.3f}")
            print(f"  con strati   G1 = {found['g1'][0]:+.3f} +-{found['g1'][1]:.3f}")
        print("  " + verdict(found))
    print()
    print("=== le altre celle, senza verdetto (D116) ===")
    pairs = [(a, b) for i, a in enumerate(MODELS) for b in MODELS[i + 1 :]]
    for commercial, open_weight in pairs:
        for stratum in STRATA:
            for instrument in INSTRUMENTS:
                found = difference_in_differences(
                    arms_items, (commercial, open_weight), stratum, instrument
                )
                if found is None:
                    continue
                print(
                    f"  {commercial} - {open_weight:<12} {stratum:<22} {instrument:<10} "
                    f"G0 {found['g0'][0]:+.3f}  G1 {found['g1'][0]:+.3f}  "
                    f"D {found['d']:+.3f} +-{found['d_se']:.3f}"
                )
    print()
    print("La verifica non riceve un verdetto (D116): nella pipeline fissa il CAS non")
    print("corregge, e contare gli errori non segnalati richiede una verita' di")
    print("riferimento sui passi che questi bracci non hanno (D24).")


def rows_for(name: str, items: Sequence[Any], scope: str) -> list[dict[str, Any]]:
    failed, total = rq4.failures(items)
    return [
        {
            "arm": name,
            "scope": scope,
            "items": total,
            "not_scored": failed,
            "stratum": stratum,
            "instrument": instrument,
            "correct": found.correct,
            "decided": found.decided,
            "undecided": found.undecided,
            "accuracy_over_decided": (found.correct / found.decided if found.decided else None),
        }
        for stratum in STRATA
        for instrument in INSTRUMENTS
        for found in (rq4.rate(items, stratum, instrument),)
    ]


def write_run(
    out_root: Path,
    rows: Sequence[Mapping[str, Any]],
    payload: Mapping[str, Any],
    digests: Mapping[str, str],
) -> Path:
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
        "criterion": "D116",
        "primary_cell": [PRIMARY_STRATUM, PRIMARY_INSTRUMENT],
        "primary_pair": list(PRIMARY_PAIR),
        "arms": [arm.name for arm in arms()],
        # What the run reports, so a run that adds a reading gets a new id rather
        # than overwriting one a table already cites.
        "readings": ["d116_primary", "d116_second_reading", "sensitivity_2026_09_27"],
        "checkpoint_digests": dict(digests),
    }
    manifest = RunManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        run_id=f"{EXPERIMENT_ID}-{canonical_hash(snapshot)[:12]}",
        created_at=dt.datetime.now(dt.UTC).isoformat(),
        experiment_id=EXPERIMENT_ID,
        research_question="rq5",
        config_hash=canonical_hash(snapshot),
        config_snapshot=snapshot,
        git=capture_git_state(),
        environment=capture_environment(),
        seeds=SeedState(seed=0),
    )
    with ResultsWriter(out_root / manifest.run_id, manifest) as writer:
        writer.write_csv("rq5_arms.csv", rows, tuple(rows[0]) if rows else ())
        writer.write_json("rq5_verdicts.json", dict(payload))
        run_dir: Path = writer.run_dir
    return run_dir


def decided_everywhere(loaded: Mapping[str, Mapping[str, Any]], named: Sequence[str]) -> set[str]:
    """The items the CAS decided in every named arm: D116's second reading.

    Not the items PRESENT in every arm. A failed generation is still a line in
    the checkpoint, so every arm holds all 312 items, and an intersection of ids
    gave back the first reading unchanged --- without the refusal that D116
    places in front of it. D116 asks for the comparison "sugli item decisi in
    tutti e quattro i bracci": no error, and a CAS verdict, in each.
    """
    return set.intersection(
        *(
            {
                item_id
                for item_id, item in loaded[name].items()
                if not item.error and item.correct.get(PRIMARY_INSTRUMENT) is not None
            }
            for name in named
        )
    )


def _print_bounds(rows: Sequence[Mapping[str, Any]]) -> None:
    for row in rows:
        print(
            f"  {row['instrument']:<10} {row['reading']:<18} "
            f"G0 {row['g0']:+.3f} +-{row['g0_se']:.3f}  "
            f"G1 {row['g1']:+.3f} +-{row['g1_se']:.3f}  "
            f"D {row['d']:+.3f} +-{row['d_se']:.3f}  {row['reading_of_d']}"
        )


def print_sensitivity(everything: Mapping[str, Sequence[Any]]) -> None:
    """The two bounds for the primary pair, then for each described pair (D131)."""
    bounds = sensitivity(everything)
    if bounds:
        print(
            "\n=== analisi di sensibilita' (2026-09-27, dopo i risultati; accanto al "
            "verdetto, mai al suo posto) ==="
        )
        _print_bounds(bounds)
    for first, second in DESCRIBED_PAIRS:
        described = sensitivity(everything, (first, second))
        if not described:
            continue
        print(f"\n=== {first} contro {second}: coppia descritta, senza verdetto (D131) ===")
        refusal = not_comparable(everything, (first, second))
        if refusal is not None:
            print(f"  i tassi di fallimento: {refusal}")
        _print_bounds(described)


def main(results: Path = _ROOT / "results", out: Path | None = None) -> int:
    loaded, digests, commits = load_arms(results)
    if not loaded:
        print("nessun braccio di RQ5 ha un checkpoint sotto results/", file=sys.stderr)
        return 2
    absent = [arm.name for arm in arms() if arm.name not in loaded]
    if absent:
        print(f"bracci ancora assenti: {absent}\n")
    print("+- e' l'errore standard binomiale: un PAVIMENTO sull'incertezza.\n")
    for name in loaded:
        print(f"{name}: commit {sorted(c[:8] for c in commits.get(name, set()))}")
    print()
    for name, items in loaded.items():
        print_arm_block(name, list(items.values()), "tutti i suoi item")

    named = [f"{side}/{condition}" for side in PRIMARY_PAIR for condition in CONDITIONS]
    shared: dict[str, list[Any]] = {}
    if all(n in loaded for n in named):
        common = decided_everywhere(loaded, named)
        in_cell = sum(1 for i in common if loaded[named[0]][i].stratum == PRIMARY_STRATUM)
        print(
            f"item decisi dal CAS in tutti e quattro i bracci della coppia primaria: "
            f"{len(common)}, di cui {in_cell} {PRIMARY_STRATUM}\n"
        )
        for name in named:
            print_arm_block(name, [loaded[name][i] for i in sorted(common)], "item comuni")
        shared = {name: [loaded[name][i] for i in sorted(common)] for name in named}

    everything = {name: list(items.values()) for name, items in loaded.items()}
    print_comparisons(everything, commits)
    if shared:
        print("\n=== seconda lettura: la cella primaria sugli item comuni (D116) ===")
        found = difference_in_differences(shared, PRIMARY_PAIR, PRIMARY_STRATUM, PRIMARY_INSTRUMENT)
        print("  " + verdict(found))

    print_sensitivity(everything)

    if out is not None:
        rows = [r for name, items in everything.items() for r in rows_for(name, items, "all")]
        rows += [r for name, items in shared.items() for r in rows_for(name, items, "common")]
        refusal, differing = primary_refusal(everything, commits)
        primary = (
            None
            if refusal is not None
            else difference_in_differences(
                everything, PRIMARY_PAIR, PRIMARY_STRATUM, PRIMARY_INSTRUMENT
            )
        )
        payload = {
            "criterion": "D116",
            "primary": primary,
            "primary_verdict": (
                f"NESSUN VERDETTO --- {refusal}" if refusal is not None else verdict(primary)
            ),
            "primary_refusal": refusal,
            "commits_differ_in": differing,
            "not_comparable": not_comparable(everything, PRIMARY_PAIR),
            "sensitivity": sensitivity(everything),
            "described_pairs": {
                f"{a}-{b}": {
                    "not_comparable": not_comparable(everything, (a, b)),
                    "sensitivity": sensitivity(everything, (a, b)),
                }
                for a, b in DESCRIBED_PAIRS
            },
            "commits": {name: sorted(c) for name, c in commits.items()},
            "absent_arms": absent,
        }
        run_dir = write_run(out, rows, payload, digests)
        print(f"\nscritto {run_dir}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=_ROOT / "results")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    raise SystemExit(main(args.results, args.out))
