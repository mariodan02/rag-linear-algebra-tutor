#!/usr/bin/env python3
"""Read a cue inventory over the prose a run actually generated.

    python scripts/attribution_review.py results/rq3_gal_final/<run> \\
        --rule eval_sets/attribution/cues_it.yaml

**What this is for.** The attribution cues were reviewed against the corpus, and
D37 records the half that mattered more as unreviewed: the sentences a model
writes. This reads a run's `steps_*.csv` --- one row per generated step --- and
prints, per cue, how many steps and items fire it, with a few of the sentences
that did, so a person can tell a reference to the course material from a
sentence that only resembles one.

**Why a script and not a one-off scan.** The first review of generated prose
found a defect (bare "testo" read as the textbook), and a finding that changes a
versioned artefact has to be reproducible by someone who was not there.

**Nothing is written.** The sentences are generated prose that may restate an
exercise, so they go to the terminal and never to a file.

**A run without retrieval is the useful control**: no material was given, so
every source-pointer cue that fires there is a false positive by construction.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from linalg_rag.evaluation.attribution import (  # noqa: E402
    AttributionRule,
    detect_attribution,
    load_attribution_rule,
)


def review(rows: list[dict[str, str]], rule: AttributionRule, examples: int = 3) -> str:
    """The per-cue report for one run's step rows."""
    steps: Counter[str] = Counter()
    items: dict[str, set[str]] = defaultdict(set)
    shown: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        for cue_id in detect_attribution(row["statement"], rule):
            steps[cue_id] += 1
            items[cue_id].add(row["item_id"])
            if len(shown[cue_id]) < examples:
                shown[cue_id].append(row["statement"][:200])
    all_items = {row["item_id"] for row in rows}
    hit = set().union(*items.values()) if items else set()
    lines = [f"{len(rows)} steps over {len(all_items)} items; {len(hit)} items fire any cue"]
    kinds = {cue.cue_id: cue.kind.value for cue in rule.cues}
    for cue_id, count in steps.most_common():
        lines.append(f"  {cue_id} ({kinds[cue_id]}): {count} steps, {len(items[cue_id])} items")
        lines += [f"      | {sentence}" for sentence in shown[cue_id]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="a run directory holding steps_*.csv")
    parser.add_argument("--rule", type=Path, default=Path("eval_sets/attribution/cues_it.yaml"))
    parser.add_argument("--examples", type=int, default=3)
    args = parser.parse_args(argv)

    files = sorted(args.run.glob("steps_*.csv"))
    if not files:
        print(f"no steps_*.csv under {args.run}: the run kept no step text", file=sys.stderr)
        return 2
    rule = load_attribution_rule(args.rule, allow_draft=True)
    for path in files:
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        print(f"== {path}  (rule {rule.version}, provenance {rule.provenance.value})")
        print(review(rows, rule, args.examples))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
