#!/usr/bin/env python3
"""Print one GAL evaluation item: its proposed stratum, metadata, text, solution.

Written for the curation of `eval_sets/gal/strata.yaml`, which proposed a
verifiability stratum for each of the 312 items and was read and signed on
2026-09-04 (D49). It is kept for re-reading an entry: the three things needed to
judge one live in three places, and two of them are gitignored derived text
(D47) that no editor opens by name:

    eval_sets/gal/strata.yaml       the proposal, and the reasoning behind it
    eval_sets/gal/items.yaml        topic, invoked labels, syllabus references
    eval_sets/gal/{problems,solutions}/<id>.tex   the text itself

    python scripts/gal_item.py gal-p005-a
    python scripts/gal_item.py --review        # the 13 entries marked REVIEW

**This reads and never writes.** It is not part of any pipeline and no figure
comes out of it; it exists so that reviewing an item is one command rather than
four file lookups, which is the difference between a curation that happens and
one that stays open.

Exit codes: 0 printed, 1 no such item.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "eval_sets" / "gal"


def _entry_lines(strata_text: str, item_id: str) -> list[str]:
    """The item's line in ``strata.yaml`` together with the comments above it.

    The comment block is what carries the argument --- ``# REVIEW`` for a
    decision, ``# NB`` for a call a later reader would otherwise re-derive --- so
    printing the value alone would print the conclusion without its reason.
    """
    key = f"  {item_id}:"
    block: list[str] = []
    for line in strata_text.splitlines():
        if line.startswith("  # ["):
            block = [line]
        elif line.startswith("  #"):
            block.append(line)
        elif line.startswith(key):
            return [*block, line]
        else:
            block = []
    return []


def _item_lines(items_text: str, item_id: str) -> list[str]:
    """The item's block in ``items.yaml``, read as text rather than parsed.

    Parsing would need the whole 312-item document in memory to return eight
    lines, and would lose the field order a reader is scanning by.
    """
    collected: list[str] = []
    for line in items_text.splitlines():
        if line.startswith("  - item_id: "):
            if collected:
                break
            if line.split(": ", 1)[1].strip() != item_id:
                continue
        elif not collected:
            continue
        collected.append(line)
    return collected


def _text(path: Path, absent: str) -> str:
    return path.read_text(encoding="utf-8") if path.is_file() else absent


def show(item_id: str, eval_dir: Path) -> int:
    strata = _entry_lines((eval_dir / "strata.yaml").read_text(encoding="utf-8"), item_id)
    if not strata:
        print(f"no item {item_id!r} in {eval_dir / 'strata.yaml'}", file=sys.stderr)
        return 1
    items = _item_lines((eval_dir / "items.yaml").read_text(encoding="utf-8"), item_id)

    print(f"\n===== {item_id} =====")
    print("\n--- proposed stratum (strata.yaml) ---")
    print("\n".join(strata))
    print("\n--- metadata (items.yaml) ---")
    print("\n".join(items) if items else "(absent: rebuild with scripts/build_gal_evalset.py)")
    print("\n--- problem ---")
    print(_text(eval_dir / "problems" / f"{item_id}.tex", "(absent: the text is gitignored)"))
    print("--- solution ---")
    print(_text(eval_dir / "solutions" / f"{item_id}.tex", "(none: the book does not solve this)"))
    return 0


def review_ids(eval_dir: Path) -> list[str]:
    """Every item whose entry carries a ``# REVIEW`` comment --- the ones to read."""
    marked: list[str] = []
    pending = False
    for line in (eval_dir / "strata.yaml").read_text(encoding="utf-8").splitlines():
        if line.startswith("  # REVIEW"):
            pending = True
        elif line.startswith("  # ["):
            pending = False
        elif pending and line.startswith("  ") and not line.lstrip().startswith("#"):
            marked.append(line.split(":", 1)[0].strip())
            pending = False
    return marked


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("item_id", nargs="*", help="e.g. gal-p005-a")
    parser.add_argument("--review", action="store_true", help="every entry marked # REVIEW")
    parser.add_argument("--list", action="store_true", help="print the ids and exit")
    parser.add_argument("--eval-dir", type=Path, default=EVAL_DIR)
    args = parser.parse_args(argv)

    ids = list(args.item_id)
    if args.review:
        ids = review_ids(args.eval_dir) + ids
    if args.list:
        print("\n".join(ids))
        return 0
    if not ids:
        parser.error("name an item, or pass --review")
    return max(show(item_id, args.eval_dir) for item_id in ids)


if __name__ == "__main__":
    raise SystemExit(main())
