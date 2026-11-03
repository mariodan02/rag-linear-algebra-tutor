#!/usr/bin/env python3
"""How much one arm moves between two runs of itself: the threat "one run per arm" (D137).

    python scripts/run_variability.py [--results results] [--out results]

**What is compared.** RQ5's Nemotron arm without retrieval, run twice: the run
the thesis reports (`rq5_nemotron_no_retrieval`) and a repetition identical but
for its `experiment_id` (`rq5_nemotron_no_retrieval_repeat`), both read from
their newest checkpoint, which after D136 is the rejudged one. Same model, same
revision, same prompts, same items, temperature 0; what differs is the serving
run, and that difference is what chapters 8 and 9 name and do not measure.

**What is reported, per stratum and instrument** (never aggregated, D1): each
run's accuracy over its decided items; the items decided in both; how many of
those change verdict, in each direction; and the exact McNemar p-value of
`scripts/paired_tests.py`. Beside them, how many items got the same solution
word for word, and the same first step: temperature 0 does not make a served
model repeat itself. The changed share is the number the threat needs: it
bounds how far one run is from another before any arm is compared.

Read through the same `read_checkpoint` and `rate` as `scripts/rq4_report.py`,
so a count here cannot disagree with the tables'.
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

FIRST = "rq5_nemotron_no_retrieval"
SECOND = "rq5_nemotron_no_retrieval_repeat"
STRATA = ("fully_verifiable", "partially_verifiable", "not_verifiable")
INSTRUMENTS = ("cas", "llm_judge")


def _script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, _ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def newest(results: Path, experiment: str) -> Path:
    found = sorted(
        (results / experiment).glob(".checkpoint-*.jsonl"), key=lambda p: p.stat().st_mtime
    )
    if not found:
        raise SystemExit(f"nessuna checkpoint in {results / experiment}")
    return found[-1]


def compare(
    rq4: Any, mcnemar: Any, first: Mapping[str, Any], second: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """One row per (stratum, instrument): the two runs side by side and their changes."""
    rows = []
    for stratum in STRATA:
        for instrument in INSTRUMENTS:
            a = rq4.rate(first.values(), stratum, instrument)
            b = rq4.rate(second.values(), stratum, instrument)
            only_first = only_second = same = 0
            for item_id, item in first.items():
                other = second.get(item_id)
                if item.stratum != stratum or other is None:
                    continue
                x, y = item.correct.get(instrument), other.correct.get(instrument)
                if x is None or y is None:
                    continue
                same += int(x == y)
                only_first += int(x is True and y is False)
                only_second += int(x is False and y is True)
            rows.append(
                {
                    "stratum": stratum,
                    "instrument": instrument,
                    "first_correct": a.correct,
                    "first_decided": a.decided,
                    "second_correct": b.correct,
                    "second_decided": b.decided,
                    "both_decided": same + only_first + only_second,
                    "changed": only_first + only_second,
                    "only_first": only_first,
                    "only_second": only_second,
                    "p": mcnemar(only_first, only_second),
                }
            )
    return rows


def solutions(lines: Sequence[str]) -> dict[str, list[str]]:
    """The statements of each item's solution, the last line holding one winning."""
    found: dict[str, list[str]] = {}
    for line in lines:
        if not line.strip():
            continue
        payload = json.loads(line)
        steps = [str(s["statement"]) for s in payload.get("steps") or []]
        if steps:
            found[str(payload["result"]["item_id"])] = steps
    return found


def identical(first: Mapping[str, list[str]], second: Mapping[str, list[str]]) -> dict[str, int]:
    """How many items solved in both runs got the same solution, and the same first step."""
    both = [k for k in first if k in second]
    return {
        "solved_in_both": len(both),
        "identical": sum(1 for k in both if first[k] == second[k]),
        "same_first_step": sum(1 for k in both if first[k][0] == second[k][0]),
    }


def failures(items: Mapping[str, Any]) -> int:
    return sum(1 for i in items.values() if i.error)


def write_run(out_root: Path, payload: Mapping[str, Any]) -> Path:
    """A manifested run holding the comparison; refused from a dirty tree."""
    import datetime as dt
    import hashlib

    from linalg_rag.manifest import (
        ResultsWriter,
        RunManifest,
        capture_environment,
        capture_git_state,
    )
    from linalg_rag.seeding import SeedState

    git = capture_git_state()
    if git.dirty:
        raise SystemExit("refusing to write from a dirty tree: the run could not be re-derived")
    text = json.dumps(payload, sort_keys=True)
    manifest = RunManifest(
        run_id=hashlib.sha256(text.encode()).hexdigest()[:12],
        created_at=dt.datetime.now(dt.UTC).isoformat(),
        experiment_id="run_variability",
        research_question="rq5",
        config_hash=hashlib.sha256(b"run_variability").hexdigest(),
        git=git,
        seeds=SeedState(seed=0, caveats=("deterministic: counts over checkpoints",)),
        environment=capture_environment(),
        notes="the Nemotron arm without retrieval against its repetition",
    )
    run_dir = out_root / "run_variability" / manifest.run_id
    with ResultsWriter(run_dir, manifest) as writer:
        writer.write_json("run_variability.json", dict(payload))
    return Path(run_dir)


def _acc(c: int, d: int) -> str:
    return f"{c / d:.3f} ({c}/{d})" if d else "--- (0)"


def show(rows: Sequence[Mapping[str, Any]]) -> None:
    for r in rows:
        acc = _acc
        print(
            f"{r['stratum']:<21} {r['instrument']:<9} "
            f"prima {acc(r['first_correct'], r['first_decided']):<16} "
            f"seconda {acc(r['second_correct'], r['second_decided']):<16} "
            f"decisi in entrambe {r['both_decided']:>3}, cambiano {r['changed']:>3} "
            f"({r['only_first']} solo nella prima, {r['only_second']} solo nella seconda), "
            f"McNemar p = {r['p']:.3f}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=_ROOT / "results")
    parser.add_argument("--out", type=Path, default=None, help="write a manifested run here")
    args = parser.parse_args(argv)

    rq4 = _script("rq4_report")
    mcnemar = _script("paired_tests").mcnemar_exact
    paths = {name: newest(args.results, name) for name in (FIRST, SECOND)}
    lines = {name: path.read_text(encoding="utf-8").splitlines() for name, path in paths.items()}
    loaded = {name: rq4.read_checkpoint(text) for name, text in lines.items()}
    rows = compare(rq4, mcnemar, loaded[FIRST], loaded[SECOND])
    same = identical(solutions(lines[FIRST]), solutions(lines[SECOND]))
    for name, path in paths.items():
        print(
            f"{name}: {path.name}, {len(loaded[name])} item, {failures(loaded[name])} non valutati"
        )
    print(
        f"risolti in entrambe {same['solved_in_both']}: soluzione identica in "
        f"{same['identical']}, stesso primo passo in {same['same_first_step']}"
    )
    show(rows)
    if args.out is not None:
        payload = {
            "checkpoints": {name: path.name for name, path in paths.items()},
            "digests": {name: rq4.digest(path) for name, path in paths.items()},
            "items": {name: len(items) for name, items in loaded.items()},
            "not_scored": {name: failures(items) for name, items in loaded.items()},
            "solutions": same,
            "rows": rows,
        }
        print(f"wrote {write_run(args.out, payload)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
