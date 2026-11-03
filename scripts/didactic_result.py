#!/usr/bin/env python3
"""Il foglio didattico compilato, sciolto con la sua chiave e ridotto a una tabella (D123).

    python scripts/didactic_result.py ~/codifica-didattica --out results/didactic_result
    python scripts/didactic_result.py ~/codifica-didattica --recode ~/ricodifica \\
        --out results/didactic_result

**Che cosa legge.** La cartella scritta da `scripts/didactic_sheet.py`, dopo la
codifica: `codifica_didattica.csv` con le caselle riempite, 0 o 1, e
`chiave_didattica.csv`, che dice di quale item e di quale braccio è ogni codice
cieco. Con `--recode`, una seconda cartella con la ricodifica a distanza di un
sottoinsieme, per l'accordo *interno* al codificatore (protocollo, §5).

**Che cosa rifiuta, prima di contare.** Una casella vuota, un valore che non è 0 o
1, un codice che la chiave non conosce. Una codifica a metà non è una codifica con
qualche «non so»: è una codifica che nessuno ha finito, e un tasso calcolato su di
essa sembrerebbe un risultato. Lo stesso rifiuto di `rq3_audit_result.py`.

**Che cosa produce**, per braccio e per indicatore, mai sommato fra famiglie né fra
bracci:

* per un indicatore **di passo**, la quota dei passi che portano l'elemento, e la
  quota delle soluzioni in cui lo porta **la maggioranza stretta** dei passi --- lo
  0/1 per soluzione del baseline (D123). Una parità vale 0: metà dei passi non è
  la maggioranza;
* per un indicatore **di soluzione**, la quota delle soluzioni che lo portano.

Ogni quota esce con il suo denominatore accanto. Il risultato è una run con
manifest sotto `results/`, da cui `make_tables.py` genera la tabella della tesi.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from linalg_rag.evaluation.didactic import (  # noqa: E402
    DidacticRubric,
    IndicatorScope,
    load_didactic_rubric,
)

EXPERIMENT_ID = "didactic_result"
DEFAULT_RUBRIC = REPO / "eval_sets" / "didactic" / "rubric.yaml"
ROW_COLUMNS = (
    "arm",
    "family",
    "indicator",
    "scope",
    "solutions",
    "solutions_present",
    "solution_share",
    "steps",
    "steps_present",
    "step_share",
)


class Mark(NamedTuple):
    """One filled box: which solution, which unit (a step or the solution), which indicator."""

    code: str
    unit: str
    indicator: str
    value: int


def _read(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise SystemExit(f"{path} does not exist")
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_marks(sheet_dir: Path) -> list[Mark]:
    """Every box, refusing the sheet if one is empty or not 0/1."""
    marks: list[Mark] = []
    empty: list[str] = []
    bad: list[str] = []
    for row in _read(sheet_dir / "codifica_didattica.csv"):
        where = f"{row['blind_code']} {row['unit']} {row['indicator']}"
        value = (row.get("value") or "").strip()
        if value == "":
            empty.append(where)
        elif value not in ("0", "1"):
            bad.append(f"{where}: {value!r}")
        else:
            marks.append(Mark(row["blind_code"], row["unit"], row["indicator"], int(value)))
    if empty or bad:
        problems = []
        if empty:
            problems.append(f"{len(empty)} empty boxes, the first: {empty[0]}")
        if bad:
            problems.append(f"{len(bad)} values that are not 0 or 1, the first: {bad[0]}")
        raise SystemExit(
            "the coding is not finished, and a rate over an unfinished coding would read "
            "as a result: " + "; ".join(problems)
        )
    return marks


def arm_of(run_dir: str) -> str:
    """The arm a key row names: the directory that holds the run or its checkpoint."""
    return Path(run_dir).parent.name


def read_key(sheet_dir: Path) -> dict[str, dict[str, str]]:
    return {row["blind_code"]: row for row in _read(sheet_dir / "chiave_didattica.csv")}


def majority(values: Sequence[int]) -> int:
    """Strict majority of the steps: a tie is not a majority (D123)."""
    return int(sum(values) * 2 > len(values)) if values else 0


def score(
    marks: Sequence[Mark], key: Mapping[str, Mapping[str, str]], rubric: DidacticRubric
) -> list[dict[str, Any]]:
    """One row per arm and indicator, with every denominator."""
    unknown = sorted({m.code for m in marks} - set(key))
    if unknown:
        raise SystemExit(f"codes the key does not know: {unknown[:5]}")
    by_solution: dict[tuple[str, str], list[int]] = defaultdict(list)
    for mark in marks:
        by_solution[(mark.code, mark.indicator)].append(mark.value)
    rows = []
    arms = sorted({arm_of(row["run_dir"]) for row in key.values()})
    for arm in arms:
        codes = [c for c, row in key.items() if arm_of(row["run_dir"]) == arm]
        for indicator in rubric.indicators:
            per_solution = [by_solution[(c, indicator.id)] for c in codes]
            per_solution = [values for values in per_solution if values]
            if indicator.scope is IndicatorScope.STEP:
                solution_values = [majority(values) for values in per_solution]
                steps = [v for values in per_solution for v in values]
            else:
                solution_values = [values[0] for values in per_solution]
                steps = []
            rows.append(
                {
                    "arm": arm,
                    "family": indicator.family.value,
                    "indicator": indicator.id,
                    "scope": indicator.scope.value,
                    "solutions": len(solution_values),
                    "solutions_present": sum(solution_values),
                    "solution_share": (
                        sum(solution_values) / len(solution_values) if solution_values else None
                    ),
                    "steps": len(steps),
                    "steps_present": sum(steps),
                    "step_share": sum(steps) / len(steps) if steps else None,
                }
            )
    return rows


def agreement(first: Sequence[Mark], second: Sequence[Mark]) -> dict[str, dict[str, Any]]:
    """Raw agreement per indicator on the boxes coded twice. No kappa: on a few dozen
    solutions its interval is wider than itself, and the discordant boxes are what
    one reads (the same choice as `rq3_audit_result.py`)."""
    before = {(m.code, m.unit, m.indicator): m.value for m in first}
    per: dict[str, list[bool]] = defaultdict(list)
    for mark in second:
        earlier = before.get((mark.code, mark.unit, mark.indicator))
        if earlier is not None:
            per[mark.indicator].append(earlier == mark.value)
    return {
        indicator: {"boxes": len(same), "agree": sum(same), "share": sum(same) / len(same)}
        for indicator, same in sorted(per.items())
    }


def write_run(out_root: Path, rows: Sequence[Mapping[str, Any]], extra: Mapping[str, Any]) -> Path:
    from linalg_rag.config import canonical_hash
    from linalg_rag.manifest import (
        MANIFEST_SCHEMA_VERSION,
        ResultsWriter,
        RunManifest,
        capture_environment,
        capture_git_state,
    )
    from linalg_rag.safety import assert_not_versioned
    from linalg_rag.seeding import SeedState

    snapshot: dict[str, Any] = {"criterion": "D123", **extra}
    manifest = RunManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        run_id=f"{EXPERIMENT_ID}-{canonical_hash(snapshot)[:12]}",
        created_at=dt.datetime.now(dt.UTC).isoformat(),
        experiment_id=EXPERIMENT_ID,
        research_question="didactic",
        config_hash=canonical_hash(snapshot),
        config_snapshot=snapshot,
        git=capture_git_state(),
        environment=capture_environment(),
        seeds=SeedState(seed=0),
    )
    run_dir = assert_not_versioned(out_root / manifest.run_id, reason="didactic result")
    with ResultsWriter(run_dir, manifest) as writer:
        writer.write_csv("didactic.csv", list(rows), ROW_COLUMNS)
        writer.write_json("didactic.json", dict(extra))
        written: Path = writer.run_dir
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sheet_dir", type=Path)
    parser.add_argument("--recode", type=Path, default=None, help="the recoding at a distance")
    parser.add_argument("--rubric", type=Path, default=DEFAULT_RUBRIC)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    rubric = load_didactic_rubric(args.rubric, allow_draft=True)
    marks = read_marks(args.sheet_dir)
    rows = score(marks, read_key(args.sheet_dir), rubric)
    extra: dict[str, Any] = {
        "rubric_version": rubric.version,
        "rubric_provenance": rubric.provenance.value,
        "solutions_coded": len({m.code for m in marks}),
    }
    if args.recode is not None:
        extra["within_coder_agreement"] = agreement(marks, read_marks(args.recode))
    if rubric.is_draft:
        print(f"griglia {rubric.version}: BOZZA, cifre su una ricostruzione (D123)")
    for row in rows:
        step = f", passi {row['steps_present']}/{row['steps']}" if row["steps"] else ""
        print(
            f"{row['arm']:<32} {row['indicator']:<22} "
            f"soluzioni {row['solutions_present']}/{row['solutions']}{step}"
        )
    if args.out is not None:
        print(f"scritto {write_run(args.out, rows, extra)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
