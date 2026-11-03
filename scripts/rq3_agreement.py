#!/usr/bin/env python3
"""RQ3's table: the two instruments crossed, one table per stratum.

    python scripts/rq3_agreement.py results/rq3_gal_full/<run_id> --leg gal
    python scripts/rq3_agreement.py results/rq3_umath_full/<run_id> --leg umath
    python scripts/rq3_agreement.py --checkpoint     # GAL, while it is still going

`aggregation.py` reports each instrument's marginal. This prints the joint
distribution --- the CAS's derivation outcome against the judge's verdict ---
because RQ3's question lives in one of its cells and in none of the marginals.

It prints counts and refuses a total: three strata are three measurements (D1),
and the module behind this raises rather than add two tables. What it does NOT
cross is the CAS row's `correct` against the judge's, and
`evaluation/agreement.py` says at length why: the two score different questions
(D21), so their difference is not a disagreement rate.

**Not UGMathBench.** That leg runs without a validator by design (D22), so
`ugmath_correctness_records` writes CAS rows and no judge rows: there is no
second instrument to cross, and what would come out is a grid of zeros reading
as perfect agreement. Refused by name here because the joint table is this
script's only purpose; the guard that matters is on the data, in
`make_tables.agreement_table`, which refuses any leg where nothing is paired.

Reads a finished run directory, or the live checkpoint (D64) so a day-long run
can be looked at while it is still going. **Nothing from an unfinished run is
reportable.**

`--checkpoint` is GAL-only, and deliberately. The GAL checkpoint carries the
`records` themselves; the U-MATH one carries results and claims, and its
correctness rows are built at the end of the run from a curated stratification.
Rebuilding them here would be a second implementation of
`umath_correctness_records` --- a second place where a stratum gets assigned,
which is what D35 and D49 exist to prevent.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from linalg_rag.evaluation.aggregation import CorrectnessRecord  # noqa: E402
from linalg_rag.evaluation.agreement import cross_tabulate, render  # noqa: E402


def _records_from_checkpoint(path: Path) -> list[CorrectnessRecord]:
    records: list[CorrectnessRecord] = []
    seen: set[str] = set()
    for line in reversed(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except Exception:
            continue  # the truncated last line of a crash
        item_id = str(payload.get("result", {}).get("item_id", ""))
        # Read backwards and keep the first sighting: a retried item (D69)
        # appends a second line, and the later one is the one that counts.
        if item_id in seen:
            continue
        seen.add(item_id)
        records.extend(CorrectnessRecord.model_validate(r) for r in payload.get("records", []))
    return records


def _records_from_run_dir(run_dir: Path, leg: str) -> list[CorrectnessRecord]:
    path = run_dir / f"correctness_{leg}.csv"
    if not path.is_file():
        raise SystemExit(
            f"{path} does not exist: is this a finished {leg} run directory? "
            "A run writes one correctness file per leg it scored."
        )
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [
        CorrectnessRecord.model_validate({k: (v if v != "" else None) for k, v in row.items()})
        for row in rows
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", nargs="?", type=Path)
    parser.add_argument(
        "--leg",
        default="gal",
        choices=("gal", "umath"),
        help=(
            "which leg's correctness rows to cross. Not ugmath: that leg runs "
            "without a validator (D22), so there is no second instrument and the "
            "table would be a grid of zeros reading as agreement."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        action="store_true",
        help=(
            "read the live checkpoint of the full GAL run instead of a run "
            "directory. GAL only: see the module docstring"
        ),
    )
    args = parser.parse_args(argv)

    if args.checkpoint and args.leg != "gal":
        parser.error(
            "--checkpoint is GAL-only: the U-MATH checkpoint carries results and "
            "claims, and its correctness rows are built at the end of the run from "
            "a curated stratification (D35, D49)"
        )

    if args.checkpoint:
        found = sorted(
            (REPO / "results").glob("rq3_gal_full*/.checkpoint-*.jsonl"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not found:
            raise SystemExit("no checkpoint found: has the run started?")
        records = _records_from_checkpoint(found[0])
        print(f"# from the LIVE checkpoint {found[0].name} --- the run is not finished,")
        print("# so nothing here is reportable.\n")
    elif args.run_dir is not None:
        records = _records_from_run_dir(args.run_dir, str(args.leg))
    else:
        parser.error("give a run directory or --checkpoint")

    print(render(cross_tabulate(records)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
