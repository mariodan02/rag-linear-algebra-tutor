#!/usr/bin/env python3
"""Gli esiti accumulati nel checkpoint di una corsa. Legge e basta.

Nato per GAL, legge tutte e tre le gambe: le righe hanno la stessa forma
`{"result": {...}}` su tutte, e per U-MATH e UGMathBench la sola differenza e'
cosa c'e' accanto. La forma comune non e' un caso --- e' cio' che evita un
secondo contatore, e il contatore e' quello che la catena HPC interroga prima di
chiedere quattro GPU.

Il checkpoint e' append-only e **puo' portare piu' righe per lo stesso item**:
un item perso per timeout non conta come fatto (D69), quindi un resume lo ritenta e
appende una seconda riga. Contare le righe direbbe percio' piu' item di quanti
ne esistano. Qui si riduce per `item_id`, e fra due righe dello stesso item
vince quella *decisa*: un errore non cancella un esito che c'e' gia'.
"""

from __future__ import annotations

import collections
import json
import sys
import textwrap
from pathlib import Path
from typing import Any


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
        print("uso: gal_progress_counts.py [--count] <checkpoint.jsonl>", file=sys.stderr)
        return 2

    results = _latest_by_item(Path(args[0]))
    if only_count:
        # Gli item finiti: quelli decisi. Un item ancora solo irraggiungibile
        # verra' richiesto di nuovo, quindi non e' fatto.
        print(sum(1 for r in results.values() if not r.get("error")))
        return 0

    counts: collections.Counter[str] = collections.Counter()
    unscored = 0
    refuted_items: list[str] = []
    for result in results.values():
        if result.get("error"):
            unscored += 1
        for key in ("cas_verified", "cas_refuted", "cas_abstained", "cas_error"):
            counts[key] += int(result.get(key) or 0)
        if int(result.get("cas_refuted") or 0):
            refuted_items.append(str(result.get("item_id")))

    print(f"  claim verificati : {counts['cas_verified']}")
    print(f"  claim REFUTATI   : {counts['cas_refuted']}")
    print(f"  claim astenuti   : {counts['cas_abstained']}")
    if unscored:
        # Fuori da ogni tasso, come vuole D2: nessuno e' stato interrogato.
        print(f"  item irraggiungibili (da ritentare al resume): {unscored}")
    if refuted_items:
        # La cella che RQ3 esiste per misurare: chi legge deve poterci andare,
        # quindi si stampano tutti. Troncare a otto nascondeva 23 item su 31 --- e
        # su una lista che serve proprio ad andarli a leggere uno per uno.
        print(f"  item con refutazioni ({len(refuted_items)}):")
        for line in textwrap.wrap(", ".join(refuted_items), width=72):
            print(f"    {line}")
        print("  (claims_gal.csv nella run dir porta il claim e la frase del CAS)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
