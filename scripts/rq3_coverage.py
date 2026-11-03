#!/usr/bin/env python3
"""Quanta parte di una soluzione il CAS arriva a giudicare, per strato.

    python scripts/rq3_coverage.py results/rq3_gal_full/<run_id>

Le tabelle di correttezza contano i **claim**. Questa conta i **passi**, e la
differenza e' il numero che la lettura delle nove bocciature del giudice ha reso
necessario: con una copertura parziale, «il CAS non ha segnalato questo passo» e
«il CAS non ha guardato questo passo» sono la stessa riga, e solo la seconda e'
una spiegazione.

Tre quantita', tenute distinte apposta:

* **copertura** --- passi che hanno prodotto almeno un claim. Sopra ci puo'
  essere un verdetto;
* **decisi** --- passi in cui almeno un claim e' stato verificato o refutato.
  L'astensione non conta: e' il caso in cui lo strumento non ha deciso (D2);
* **muti** --- item che hanno scritto una soluzione e formalizzato nulla. Sono
  gli item su cui il giudice e' l'unico strumento (§2.7.3), quindi si contano a
  parte e non si diluiscono in una media.

Non stampa un totale fra strati: sono tre misure, non tre addendi (D1).
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

csv.field_size_limit(10**7)

STRATUM_ORDER = ("fully_verifiable", "partially_verifiable", "not_verifiable")
DECIDED = frozenset({"verified", "refuted"})


def _rows(run_dir: Path, name: str) -> list[dict[str, str]]:
    path = run_dir / name
    if not path.is_file():
        raise SystemExit(f"{path} does not exist: is this a finished GAL run directory?")
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)

    results = _rows(args.run_dir, "results_gal.csv")
    claims = _rows(args.run_dir, "claims_gal.csv")

    stratum_of = {r["item_id"]: r["stratum"] for r in results}
    # Un passo puo' portare piu' claim: si riduce a (item, passo) prima di
    # contare, altrimenti un passo con tre claim varrebbe tre passi.
    per_step: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in claims:
        per_step[(row["item_id"], row["step_index"])].add(row["outcome"])

    covered: dict[str, int] = defaultdict(int)
    decided: dict[str, int] = defaultdict(int)
    for (item_id, _step), outcomes in per_step.items():
        stratum = stratum_of.get(item_id, "?")
        covered[stratum] += 1
        if outcomes & DECIDED:
            decided[stratum] += 1

    steps: dict[str, int] = defaultdict(int)
    mute: dict[str, int] = defaultdict(int)
    items: dict[str, int] = defaultdict(int)
    for r in results:
        if r.get("error"):
            # Irraggiungibile: nessuno e' stato interrogato, quindi non entra in
            # nessun denominatore (D2, D69).
            continue
        n = int(r["n_steps"] or 0)
        if n == 0:
            continue
        stratum = r["stratum"]
        items[stratum] += 1
        steps[stratum] += n
        if int(r["n_claims"] or 0) == 0:
            mute[stratum] += 1

    print(f"corsa: {args.run_dir.name}\n")
    header = f"  {'strato':<24}{'item':>6}{'passi':>7}{'coperti':>9}{'decisi':>9}{'muti':>6}"
    print(header)
    for stratum in STRATUM_ORDER:
        if not items[stratum]:
            continue
        n = steps[stratum]
        print(
            f"  {stratum:<24}{items[stratum]:>6}{n:>7}"
            f"{covered[stratum]:>6} {covered[stratum] / n:>5.0%}"
            f"{decided[stratum]:>6} {decided[stratum] / n:>5.0%}"
            f"{mute[stratum]:>6}"
        )
    print(
        "\nCoperto = il passo ha prodotto almeno un claim. Deciso = almeno uno\n"
        "verificato o refutato; un passo solo astenuto e' coperto e non deciso.\n"
        "Muti = item con una soluzione e nessun claim: li' il giudice e' solo.\n"
        "Nessun totale fra strati: sono tre misure, non tre addendi (D1)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
