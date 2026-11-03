#!/usr/bin/env python3
"""La stessa corsa ri-decisa con una tolleranza, senza rifare la corsa (D34).

    python scripts/rq3_tolerance.py results/rq3_umath_final/<run_id> --tolerance 1e-9

D34 dichiara `tolerance: null` come configurazione primaria e mette la banda in
un braccio a parte, dicendo che **il numero da riportare e' la differenza fra le
due corse**. Questo script produce quella differenza **senza chiedere una GPU**:
le asserzioni sono conservate per intero nei `claims_*.csv` (D65, D67, D88), e
decidere di nuovo un claim non richiede il modello che lo ha scritto.

**Cosa NON e'.** Non e' una corsa nuova e non scrive dentro la directory della
corsa: nessun `experiment_id`, nessun manifesto, nessuna riga che possa essere
scambiata per un risultato prodotto da quella configurazione. Le due corse che
D34 confronta restano due corse; questa e' la lettura che dice **quanto della
differenza e' la tolleranza e quanto no**, e va rifatta come corsa vera se la
banda diventa la configurazione riportata.

**Perche' serve su U-MATH e non su GAL.** GAL e' algebra lineare simbolica: i
suoi claim portano frazioni e radicali, e l'uguaglianza esatta e' la domanda
giusta. U-MATH e UGMathBench portano problemi applicati in aritmetica decimale,
dove il modello scrive `(1.09)**8 = 1.992562642` --- vero a meno di 10^-10 e
falso in QQ. Senza questa lettura quel rifiuto entra in una tabella di
correttezza come se il sistema avesse sbagliato il conto.

**Rifiuti, gli stessi delle altre letture.** Nessun totale fra strati (D1); le
astensioni restano fuori da ogni tasso (D2); e un claim che non si ricostruisce
dal CSV **non diventa un verdetto** --- si conta a parte, perche' la differenza
fra un dato e la sua assenza e' il difetto che questo repository continua a
incontrare.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from linalg_rag.verification.dispatch import Budgets, verify_claim  # noqa: E402
from linalg_rag.verification.schema import ClaimEnvelope  # noqa: E402

csv.field_size_limit(10**7)

STRATUM_ORDER = ("fully_verifiable", "partially_verifiable", "not_verifiable")


def _rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise SystemExit(f"{path} non esiste: e' una directory di corsa finita?")
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _one(run_dir: Path, prefix: str) -> Path:
    found = sorted(run_dir.glob(f"{prefix}_*.csv"))
    if len(found) != 1:
        raise SystemExit(
            f"{run_dir} contiene {len(found)} file `{prefix}_*.csv`: una directory di "
            "corsa ne porta esattamente uno."
        )
    return found[0]


def redecide(
    claims: list[dict[str, str]], strata: dict[str, str], budgets: Budgets
) -> tuple[dict[str, Counter[tuple[str, str]]], int]:
    """Ogni claim deciso di nuovo, e quanti non si sono potuti ricostruire.

    La coppia contata e' (esito registrato, esito nuovo), per strato: e' la sola
    forma in cui la differenza si legge senza sommare cose diverse. Un claim che
    non si ricostruisce dal CSV non entra in nessuna cella.
    """
    moved: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
    unreadable = 0
    for row in claims:
        stratum = strata.get(row["item_id"])
        if stratum is None or not row.get("expression"):
            unreadable += 1
            continue
        try:
            envelope = ClaimEnvelope.model_validate(json.loads(row["expression"]))
        except Exception:
            # Un claim che il CSV non restituisce non e' un claim che cambia
            # esito: e' un claim che questa lettura non ha potuto leggere.
            unreadable += 1
            continue
        verdict = verify_claim(envelope, budgets)
        moved[stratum][(row["outcome"], verdict.outcome.value)] += 1
    return moved, unreadable


def report(moved: dict[str, Counter[tuple[str, str]]], unreadable: int, tolerance: float) -> None:
    print(f"tolleranza applicata: {tolerance:g}\n")
    for stratum in [*STRATUM_ORDER, *sorted(set(moved) - set(STRATUM_ORDER))]:
        counts = moved.get(stratum)
        if not counts:
            continue
        changed = {pair: n for pair, n in counts.items() if pair[0] != pair[1]}
        total = sum(counts.values())
        print(f"--- {stratum} ---")
        print(f"  claim ri-decisi        {total}")
        print(f"  esito cambiato         {sum(changed.values())}")
        for (before, after), n in sorted(changed.items(), key=lambda kv: -kv[1]):
            print(f"     {before:>10} -> {after:<10} {n}")
        if not changed:
            print("     nessuno: su questo strato la tolleranza non sposta niente")
        print()
    if unreadable:
        print(f"{unreadable} claim non ricostruibili dal CSV, fuori da ogni cella.")
    print("Nessun totale fra strati (D1). Questa non e' una corsa: e' la stessa")
    print("corsa riletta, e la differenza qui sopra e' cio' che D34 chiede.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--tolerance", type=float, default=1.0e-9)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--max-entries", type=int, default=1024)
    args = parser.parse_args(argv)

    claims = _rows(_one(args.run_dir, "claims"))
    strata = {row["item_id"]: row["stratum"] for row in _rows(_one(args.run_dir, "correctness"))}
    budgets = Budgets(tolerance=args.tolerance, seconds=args.seconds, max_entries=args.max_entries)
    moved, unreadable = redecide(claims, strata, budgets)
    report(moved, unreadable, args.tolerance)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
