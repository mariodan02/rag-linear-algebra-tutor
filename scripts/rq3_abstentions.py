#!/usr/bin/env python3
"""Perche' il CAS non ha deciso, con la riga ambigua sciolta in due.

    python scripts/rq3_abstentions.py results/rq3_gal_final/<run_id>

Il tasso di astensione si riporta accanto a ogni accuratezza e mai dentro (D2),
ma un tasso non dice **cosa** manca. Le tabelle lo decompongono per
`AbstentionReason`, e li' una delle etichette ne nasconde due:

* il tipo **non ha un handler** --- il verificatore e' parziale e si vede
  (D15). Allargare la grammatica lo toglie;
* il tipo **ha un handler che ha declinato** la forma di quel claim. Allargare
  la grammatica non lo tocca affatto: e' il caso in cui lo strumento sa che
  domanda gli e' stata fatta e risponde che non e' la sua.

Le due arrivano al CSV con la stessa `abstention_reason`
(`unsupported_claim_kind`), perche' `dispatch.verify_claim` e il check che
declina la sollevano entrambi --- e leggerle insieme dice «serve piu' grammatica»
dove la grammatica non c'entra. Su GAL le due letture danno **51 e 0**.

**Perche' qui e non nel verificatore (D85).** Un `AbstentionReason` in piu' cambia le
righe che una corsa scrive, e le corse chiuse resterebbero non riproducibili dal
loro stesso codice: il CSV direbbe una cosa che quella versione non poteva
scrivere. Questo script legge l'output com'e' e chiede **al codice** quali tipi
il dispatch decide (`supported_claim_kinds`), che e' la stessa fonte da cui la
distinzione nascerebbe. Quando un `AbstentionReason` nuovo verra' introdotto,
lo sara' per le corse successive e questa lettura restera' valida per le
precedenti.

**Due rifiuti.**

* **Nessun totale fra strati** (D1): le astensioni di uno strato certificato e
  di uno giudicato non si sommano, perche' non misurano la stessa cosa.
* **Nessun tasso su cio' che il modello non ha formalizzato.** Un passo senza
  claim non e' un'astensione: nessuno ha chiesto niente al CAS. Quella e' la
  copertura, e la conta `rq3_coverage.py`.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from linalg_rag.types import ClaimKind  # noqa: E402
from linalg_rag.verification.dispatch import supported_claim_kinds  # noqa: E402

csv.field_size_limit(10**7)

STRATUM_ORDER = ("fully_verifiable", "partially_verifiable", "not_verifiable")
UNSUPPORTED = "unsupported_claim_kind"

#: Le due letture di `unsupported_claim_kind`, tenute separate perche'
#: implicano lavori diversi.
NO_HANDLER = "tipo senza handler"
DECLINED = "handler che ha declinato"


def _one(run_dir: Path, prefix: str) -> Path:
    """L'unico `<prefix>_<leg>.csv` della corsa, o un errore che dice quale."""
    found = sorted(run_dir.glob(f"{prefix}_*.csv"))
    if len(found) != 1:
        raise SystemExit(
            f"{run_dir} contiene {len(found)} file `{prefix}_*.csv`: "
            "una directory di corsa ne porta esattamente uno."
        )
    return found[0]


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def strata_of(run_dir: Path) -> dict[str, str]:
    """Item -> strato, letto dalla tabella di correttezza.

    E' li' e non in `results_*.csv` perche' solo una gamba scrive lo strato
    accanto al risultato, mentre la tabella di D1 lo porta per costruzione.
    """
    return {row["item_id"]: row["stratum"] for row in _rows(_one(run_dir, "correctness"))}


def reading_of(kind: str) -> str:
    """Quale delle due astensioni e', chiesto al dispatch e non al testo.

    Un tipo che il dispatch conosce e che ha comunque risposto
    `unsupported_claim_kind` e' un handler che ha declinato la forma del claim:
    l'unico altro modo di produrre quella ragione e' non avere handler affatto.
    """
    try:
        parsed = ClaimKind(kind)
    except ValueError:
        return NO_HANDLER
    return DECLINED if parsed in supported_claim_kinds() else NO_HANDLER


def decompose(claims: list[dict[str, str]], strata: dict[str, str]) -> dict[str, Counter[str]]:
    """Per strato, le ragioni dell'astensione, con la riga ambigua sciolta."""
    table: dict[str, Counter[str]] = defaultdict(Counter)
    for row in claims:
        if row["outcome"] != "abstained":
            continue
        stratum = strata.get(row["item_id"])
        if stratum is None:
            # Un claim di un item che la tabella di correttezza non porta non
            # ha strato, e senza strato non ha riga (D1). Contarlo altrove
            # sarebbe un totale fra strati travestito.
            table["senza strato"][row["abstention_reason"]] += 1
            continue
        reason = row["abstention_reason"]
        if reason == UNSUPPORTED:
            reason = f"{reason} / {reading_of(row['kind'])}"
        table[stratum][reason] += 1
    return table


def declining_kinds(claims: list[dict[str, str]]) -> Counter[str]:
    """Quali tipi declinano, per sapere dove guardare dopo."""
    return Counter(
        row["kind"]
        for row in claims
        if row["outcome"] == "abstained"
        and row["abstention_reason"] == UNSUPPORTED
        and reading_of(row["kind"]) == DECLINED
    )


def report(table: dict[str, Counter[str]], declining: Counter[str]) -> None:
    for stratum in [*STRATUM_ORDER, *sorted(set(table) - set(STRATUM_ORDER))]:
        counts = table.get(stratum)
        if not counts:
            continue
        print(f"\n--- {stratum} ---")
        for reason, n in counts.most_common():
            print(f"{n:6d}  {reason}")
    if declining:
        print("\ntipi che hanno declinato la forma del claim:")
        for kind, n in declining.most_common():
            print(f"{n:6d}  {kind}")
        print(
            "  Allargare la grammatica non tocca queste righe: l'handler c'e' "
            "ed e' la domanda a essere di un altro tipo."
        )
    print("\nNessun totale fra strati (D1), e nessun tasso: qui si contano le")
    print("astensioni, non i passi su cui nessuno ha chiesto niente.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)

    claims = _rows(_one(args.run_dir, "claims"))
    table = decompose(claims, strata_of(args.run_dir))
    report(table, declining_kinds(claims))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
