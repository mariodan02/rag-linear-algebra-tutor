#!/usr/bin/env python3
"""Quante asserzioni di una corsa non potevano fallire, e che esito hanno avuto (D104).

    python scripts/rq3_vacuous_claims.py results/rq3_gal_final/<run_id>

**Perche' esiste.** Un'asserzione che non puo' fallire --- una matrice uguale a se
stessa, un'applicazione lineare che "ha matrice A" nelle basi canoniche quando
`A` e' la matrice data --- se il CAS la verifica produce un VERIFIED che non
certifica niente, indistinguibile da uno vero (D60). La guardia che le rifiuta
alla costruzione ne lasciava passare tre forme, e l'audit umano le ha trovate.
Questo script conta quante ce ne sono in una corsa **gia' chiusa**, e con che
esito, senza rifarla.

**La guardia e' l'unica fonte.** Non c'e' un secondo criterio scritto qui: ogni
asserzione conservata viene ri-validata con `ClaimEnvelope`, e conta come vuota
se e solo se la guardia la rifiuta come tale. Un conteggio con una regola sua
potrebbe divergere dal codice che la corsa successiva usera', ed e' esattamente
cosi' che il primo conto di questa voce era sbagliato (31 invece di 32: due
grafie della base canonica).

**Cosa NON fa.** Non corregge i verdetti della corsa, che restano quelli
prodotti dalla guardia di allora: chi li cita deve dire quanti dei verificati
sono vuoti, e questo script e' dove si legge.

**Con `--items`, il riconteggio per item.** Una cifra per item («21 derivazioni
verificate su 63 risposte certificate») e' una cifra di verificati, e va citata
con quanti di quegli item reggono su un'asserzione vuota. Il riconteggio rifa'
`solution_correctness` sui claim conservati con le vuote messe ad ABSTAINED ---
cio' che la guardia estesa ne fa nelle corse successive (D104) --- e nient'altro.
Prima pero' rifa' lo stesso conto **senza** sostituire, e rifiuta se non
riproduce il `correctness_*.csv` della corsa: un riconteggio che non ritrova i
numeri ufficiali non ha titolo a correggerli. Il riconteggio non sostituisce le
cifre della corsa (D85): si cita accanto.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from pydantic import ValidationError  # noqa: E402

from linalg_rag.evaluation.aggregation import solution_correctness  # noqa: E402
from linalg_rag.types import (  # noqa: E402
    Instrument,
    VerifiabilityStratum,
    VerificationOutcome,
)
from linalg_rag.verification.schema import ClaimEnvelope  # noqa: E402

#: Ogni rifiuto della guardia contro le tautologie porta questa frase; un test la
#: tiene in tutti i messaggi, perche' e' cio' che qui separa "vuota" da
#: "malformata per un'altra ragione".
VACUOUS_MARK = "cannot fail"


def is_vacuous(expression: str) -> bool | None:
    """True se la guardia la rifiuta come vuota, False se la accetta, None se il
    claim e' malformato per un'altra ragione (non e' affar suo)."""
    try:
        ClaimEnvelope.model_validate(json.loads(expression))
    except json.JSONDecodeError:
        return None
    except ValidationError as exc:
        return True if VACUOUS_MARK in str(exc) else None
    return False


#: Una riga di correttezza ridotta a cio' che il riconteggio confronta: `correct`
#: e `derivation` come stanno nel CSV, stringa vuota dove il valore manca.
Verdict = tuple[str, str]


def _verdict(
    item_id: str, stratum: str, claims: list[dict[str, str]], *, drop_vacuous: bool
) -> Verdict:
    outcomes = {
        c["claim_id"]: (
            VerificationOutcome.ABSTAINED
            if drop_vacuous and c.get("expression") and is_vacuous(c["expression"])
            else VerificationOutcome(c["outcome"])
        )
        for c in claims
    }
    record = solution_correctness(
        item_id,
        VerifiabilityStratum(stratum),
        outcomes,
        final_claim_ids=[c["claim_id"] for c in claims if c["is_final"] == "True"],
        instrument=Instrument.CAS,
    )
    correct = "" if record.correct is None else str(record.correct)
    return correct, record.derivation.value if record.derivation else ""


def recount(
    claims: list[dict[str, str]], correctness: list[dict[str, str]]
) -> dict[str, tuple[str, Verdict, Verdict]]:
    """Per ogni item con claim: strato, verdetto della corsa, verdetto con le vuote
    astenute. Rifiuta se il conto senza sostituzione non riproduce la corsa."""
    by_item: dict[str, list[dict[str, str]]] = {}
    for claim in claims:
        by_item.setdefault(claim["item_id"], []).append(claim)
    result: dict[str, tuple[str, Verdict, Verdict]] = {}
    mismatched = []
    for row in correctness:
        if row["instrument"] != Instrument.CAS.value or row["item_id"] not in by_item:
            continue
        item, stratum = row["item_id"], row["stratum"]
        official = (row["correct"], row["derivation"])
        if _verdict(item, stratum, by_item[item], drop_vacuous=False) != official:
            mismatched.append(item)
            continue
        result[item] = (
            stratum,
            official,
            _verdict(item, stratum, by_item[item], drop_vacuous=True),
        )
    if mismatched:
        raise SystemExit(
            f"il conto dai claim non riproduce la corsa su {len(mismatched)} item "
            f"({', '.join(mismatched[:5])}...): nessun riconteggio"
        )
    return result


def _print_items(recounted: dict[str, tuple[str, Verdict, Verdict]]) -> None:
    """Per strato, mai sommati (D1): le risposte certificate e le loro derivazioni,
    come le riporta la corsa e con le vuote astenute; poi gli item che cambiano."""
    print(f"\nriconteggio per item: {len(recounted)} item con claim, la corsa riprodotta su tutti")
    for stratum in VerifiabilityStratum:
        rows = [(i, o, n) for i, (s, o, n) in recounted.items() if s == stratum.value]
        if not rows:
            continue
        before = Counter(o[1] for _, o, _ in rows if o[0] == "True")
        after = Counter(n[1] for _, _, n in rows if n[0] == "True")
        certified = f"{sum(before.values())} -> {sum(after.values())}"
        print(f"\n  {stratum.value}: risposta certificata {certified}")
        for outcome in VerificationOutcome:
            o = outcome.value
            print(f"    derivazione {o:<10} {before[o]:4d} -> {after[o]:4d}")
        for item, old, new in sorted(rows):
            if old != new:
                was, now = "/".join(v or "-" for v in old), "/".join(v or "-" for v in new)
                print(f"    {item}: correct {was} -> {now}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument(
        "--items",
        action="store_true",
        help="riconta le risposte certificate e le derivazioni per item, con le vuote astenute",
    )
    args = parser.parse_args(argv)

    found = sorted(args.run_dir.glob("claims_*.csv"))
    if len(found) != 1:
        raise SystemExit(f"{args.run_dir} ha {len(found)} file claims_*.csv, ne serve uno")
    csv.field_size_limit(10**7)
    with found[0].open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    outcomes: Counter[str] = Counter(r["outcome"] for r in rows)
    vacuous: Counter[tuple[str, str]] = Counter()
    for row in rows:
        if row.get("expression") and is_vacuous(row["expression"]):
            vacuous[(row["kind"], row["outcome"])] += 1

    total = sum(vacuous.values())
    print(f"claim nella corsa: {len(rows)}   vuoti (la guardia li rifiuterebbe): {total}")
    for (kind, outcome), count in sorted(vacuous.items(), key=lambda kv: -kv[1]):
        print(f"  {count:4d}  {kind:<24} {outcome}")
    verified = sum(c for (_, o), c in vacuous.items() if o == "verified")
    if outcomes["verified"]:
        print(
            f"\nverificati vuoti: {verified} su {outcomes['verified']} verificati "
            f"({100 * verified / outcomes['verified']:.1f}%). Ognuno e' un VERIFIED che "
            "non certifica niente."
        )
    if args.items:
        correctness = sorted(args.run_dir.glob("correctness_*.csv"))
        if len(correctness) != 1:
            raise SystemExit(
                f"{args.run_dir} ha {len(correctness)} file correctness_*.csv, ne serve uno"
            )
        with correctness[0].open(encoding="utf-8", newline="") as handle:
            _print_items(recount(rows, list(csv.DictReader(handle))))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
