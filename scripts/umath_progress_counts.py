#!/usr/bin/env python3
"""Gli esiti accumulati nel checkpoint di una corsa U-MATH. Legge e basta.

Gemello di `gal_progress_counts.py`, con una differenza di sostanza: la gamba
U-MATH registra gia' il confronto fra i due strumenti item per item
(`item_verdict`), quindi la cella su cui RQ3 gira --- `judge_false_positive`,
il giudice accetta una derivazione che il CAS refuta --- si legge direttamente
invece di doverla incrociare.

Il checkpoint e' append-only e puo' portare piu' righe per lo stesso item: uno
non risposto dall'endpoint non conta come fatto (D69), quindi un resume lo
ritenta. Si riduce per `item_id`, e fra due righe vince quella *decisa*.
"""

from __future__ import annotations

import collections
import json
import sys
import textwrap
from pathlib import Path
from typing import Any

VERDICT_LABELS = {
    "agree_sound": "concordi, sana",
    "agree_unsound": "concordi, NON sana",
    "judge_false_positive": "GIUDICE FALSO POSITIVO (la cella di RQ3)",
    "judge_false_negative": "giudice falso negativo",
    "outside_symbolic_reach": "fuori dalla portata simbolica",
    "undecided": "indeciso",
}


def _latest_by_item(path: Path) -> dict[str, dict[str, Any]]:
    best: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            result = json.loads(line)["result"]
        except Exception:
            # A truncated final line is the crash this file exists to survive.
            continue
        item_id = str(result.get("item_id"))
        previous = best.get(item_id)
        if previous is not None and not previous.get("error"):
            continue
        best[item_id] = result
    return best


def main(argv: list[str] | None = None) -> int:
    args = list(argv if argv is not None else sys.argv[1:])
    only_count = "--count" in args
    args = [a for a in args if a != "--count"]
    if not args:
        print("uso: umath_progress_counts.py [--count] <checkpoint.jsonl>", file=sys.stderr)
        return 2

    results = _latest_by_item(Path(args[0]))
    if only_count:
        print(sum(1 for r in results.values() if not r.get("error")))
        return 0

    counts: collections.Counter[str] = collections.Counter()
    verdicts: collections.Counter[str] = collections.Counter()
    unscored = 0
    fp_items: list[str] = []
    for result in results.values():
        if result.get("error"):
            unscored += 1
            continue
        for key in ("cas_verified", "cas_refuted", "cas_abstained", "cas_error"):
            counts[key] += int(result.get(key) or 0)
        verdicts[str(result.get("item_verdict"))] += 1
        if int(result.get("n_judge_false_positive") or 0):
            fp_items.append(str(result.get("item_id")))

    print(f"  claim verificati : {counts['cas_verified']}")
    print(f"  claim REFUTATI   : {counts['cas_refuted']}")
    print(f"  claim astenuti   : {counts['cas_abstained']}")
    if unscored:
        # Fuori da ogni tasso, come vuole D2: nessuno e' stato interrogato.
        print(f"  item irraggiungibili (da ritentare al resume): {unscored}")
    print("  --- verdetto per item ---")
    for key, label in VERDICT_LABELS.items():
        if verdicts[key]:
            print(f"  {verdicts[key]:4d}  {label}")
    if fp_items:
        # La cella che RQ3 esiste per misurare: chi legge deve poterci andare.
        print(f"  item con falso positivo del giudice ({len(fp_items)}):")
        for line in textwrap.wrap(", ".join(fp_items), width=72):
            print(f"    {line}")
        print("  (claims_umath.csv nella run dir porta il claim e la frase del CAS)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
