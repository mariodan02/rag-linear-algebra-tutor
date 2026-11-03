#!/usr/bin/env python3
"""Il foglio codificato, riletto e incrociato con la chiave (D24).

    python scripts/rq3_audit_result.py <dir-audit>
    python scripts/rq3_audit_result.py <dir-audit> --second <foglio-secondo-codificatore>

`rq3_audit_sheet.py` scrive il foglio cieco e la chiave che lo scioglie. Questo
script e' l'altra meta': legge il foglio **compilato** e produce la cifra che
chiude RQ3 --- *quando il CAS ha refutato, aveva ragione?*

**Esiste perche' quella cifra non puo' venire da un heredoc.** La convenzione del
repository e' che ogni numero citato sia riprodotto da uno script versionato a
partire da input versionati, e finora l'incrocio fra codifica e chiave non
esisteva da nessuna parte: il foglio si generava e poi la risposta si sarebbe
ricavata a mano, una volta, senza che nessuno potesse rifarla.

**Si legge il markdown compilato, non un CSV a parte.** Chiedere a chi codifica
di riempire un CSV accanto al foglio invita l'errore di trascrizione, e un
errore di trascrizione in questa direzione e' indistinguibile da un giudizio.

## Cosa NON fa, e sono rifiuti non omissioni

* **Non aggrega fra strati** (D1). Una cifra che spanna due strati non ha
  interpretazione, e questo script non la calcola nemmeno per stamparla.
* **Non piega gli indecisi negli sbagliati** (D2). "non so decidere" e' una
  terza colonna, fuori da ogni tasso, come le astensioni del CAS.
* **Non riporta un tasso su una codifica parziale.** Un blocco senza casella
  spuntata non e' un "non so": e' un blocco che nessuno ha ancora letto, e la
  differenza e' fra un dato e la sua assenza.
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

CORRECT = "corretta"
WRONG = "sbagliata"
UNSURE = "non so decidere"

_BLOCK = re.compile(r"^## ([A-Z]\d{4})\s*$", re.M)
_TICKED = re.compile(r"^\s*-\s*\[[xX]\]\s*(.+?)\s*$", re.M)
_STEP = re.compile(r"primo passo sbagliato:\s*([^\s_].*?)\s*$", re.M)
_NOTE = re.compile(r"^note:\s*(.*?)\s*$", re.M)

#: Le tre caselle di verdetto, riconosciute dal loro inizio: il foglio le scrive
#: senza accenti (`e'`), e ancorarsi al testo intero le renderebbe fragili a una
#: virgola aggiunta da chi codifica.
_VERDICTS = {
    "la soluzione e' corretta": CORRECT,
    "e' sbagliata": WRONG,
    "non so decidere": UNSURE,
}
_CONSULTED = "ho consultato"


@dataclass(frozen=True)
class Coding:
    """Come una persona ha codificato un blocco."""

    blind_code: str
    verdict: str
    first_wrong_step: str
    consulted_reference: bool
    note: str


class SheetError(RuntimeError):
    """Il foglio non si puo' leggere come una codifica."""


def _verdict_of(text: str, verdicts: Mapping[str, str] = _VERDICTS) -> str | None:
    for prefix, verdict in verdicts.items():
        if text.startswith(prefix):
            return verdict
    return None


def parse_sheet(
    path: Path, verdicts: Mapping[str, str] = _VERDICTS
) -> tuple[list[Coding], list[str]]:
    """Le codifiche, e i codici dei blocchi ancora vuoti.

    I due valori tornano separati perche' sono cose diverse: un blocco vuoto non
    e' un giudizio incerto, e' un blocco che nessuno ha letto.

    `verdicts` e' il vocabolario delle caselle, parametro e non costante perche'
    esiste un secondo foglio --- quello a livello di asserzione (D92) --- che ne
    ha quattro e in cui la terza non ha analogo qui. La FORMA di un foglio
    compilato e' la stessa (blocchi, caselle spuntate, `note:`) e duplicare
    questa funzione per cambiarle il dizionario avrebbe prodotto due parser da
    tenere in passo, che e' come nascono le divergenze silenziose.
    """
    text = path.read_text(encoding="utf-8")
    marks = list(_BLOCK.finditer(text))
    if not marks:
        raise SheetError(f"{path} non contiene blocchi `## Annnn`: e' un foglio d'audit?")

    codings: list[Coding] = []
    untouched: list[str] = []
    for index, mark in enumerate(marks):
        code = mark.group(1)
        end = marks[index + 1].start() if index + 1 < len(marks) else len(text)
        block = text[mark.end() : end]

        ticked = [m.group(1) for m in _TICKED.finditer(block)]
        ticked_verdicts = [v for v in (_verdict_of(t, verdicts) for t in ticked) if v is not None]
        if not ticked_verdicts:
            untouched.append(code)
            continue
        if len(ticked_verdicts) > 1:
            raise SheetError(
                f"{code}: {len(ticked_verdicts)} caselle di verdetto spuntate "
                f"({ticked_verdicts}). "
                "Due verdetti non sono un verdetto incerto --- correggi il foglio."
            )
        step = _STEP.search(block)
        note = _NOTE.search(block)
        codings.append(
            Coding(
                blind_code=code,
                verdict=ticked_verdicts[0],
                first_wrong_step=step.group(1) if step else "",
                consulted_reference=any(t.startswith(_CONSULTED) for t in ticked),
                note=note.group(1) if note else "",
            )
        )
    return codings, untouched


def read_key(path: Path) -> dict[str, dict[str, str]]:
    if not path.is_file():
        raise SheetError(f"{path} non esiste: la chiave e' scritta accanto al foglio.")
    with path.open(encoding="utf-8") as handle:
        return {row["blind_code"]: row for row in csv.DictReader(handle)}


def _refuted(row: dict[str, str]) -> bool:
    return int(row.get("cas_refuted") or 0) > 0


def cross(
    codings: list[Coding], key: dict[str, dict[str, str]]
) -> dict[str, Counter[tuple[str, str]]]:
    """La tabella per strato: (il CAS ha refutato?) x (verdetto umano).

    Per strato e mai aggregata (D1). Lo strato viene dalla chiave, che lo copia
    dall'eval set curato --- non si deduce qui.
    """
    tables: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
    for coding in codings:
        row = key.get(coding.blind_code)
        if row is None:
            raise SheetError(
                f"{coding.blind_code} non e' nella chiave: foglio e chiave vengono da "
                "generazioni diverse, e incrociarli darebbe un accostamento casuale."
            )
        stratum = row.get("stratum") or "(senza strato)"
        tables[stratum][("refutata" if _refuted(row) else "non refutata", coding.verdict)] += 1
    return tables


def agreement(first: list[Coding], second: list[Coding]) -> tuple[int, int, list[str]]:
    """Accordo grezzo sul sottoinsieme in doppia codifica (§5).

    Restituisce (concordi, totale, codici discordi). **Non calcola una kappa**:
    la kappa dipende dalle prevalenze, e su un sottoinsieme di 25 item una kappa
    e' un numero con un intervallo piu' largo di se stesso. L'accordo grezzo e i
    codici discordi sono cio' che si puo' leggere; i secondi valgono piu' del
    primo, perche' si guardano uno per uno.
    """
    by_code = {c.blind_code: c.verdict for c in second}
    shared = [c for c in first if c.blind_code in by_code]
    disagreed = [c.blind_code for c in shared if by_code[c.blind_code] != c.verdict]
    return len(shared) - len(disagreed), len(shared), disagreed


def report(
    tables: dict[str, Counter[tuple[str, str]]], untouched: list[str], total_blocks: int
) -> None:
    """Le tabelle, e sopra a tutto quanto del foglio e' stato letto davvero."""
    coded = total_blocks - len(untouched)
    print(f"blocchi nel foglio      {total_blocks}")
    print(f"  codificati            {coded}")
    print(f"  ancora vuoti          {len(untouched)}")
    if untouched:
        print("\nATTENZIONE: la codifica non e' finita. Le tabelle sotto descrivono i")
        print("blocchi letti, e un tasso su una codifica parziale non e' il tasso")
        print("dell'audit --- l'ordine del foglio e' mescolato, quindi un prefisso e' un")
        print("campione casuale valido, ma va riportato come tale e con la sua taglia.")

    for stratum, table in sorted(tables.items()):
        print(f"\n--- {stratum} ---")
        print(f"{'':<16}{WRONG:>12}{CORRECT:>11}{'non so':>9}")
        for group in ("refutata", "non refutata"):
            row = [table[(group, v)] for v in (WRONG, CORRECT, UNSURE)]
            if any(row):
                print(f"CAS {group:<12}{row[0]:>12}{row[1]:>11}{row[2]:>9}")
        decided = table[("refutata", WRONG)] + table[("refutata", CORRECT)]
        if decided:
            right = table[("refutata", WRONG)]
            print(
                f"  quando il CAS ha refutato aveva ragione: {right}/{decided} "
                f"({100 * right / decided:.0f}% delle decise)"
            )
    print("\nNessun totale fra strati: una cifra che spanna due strati non ha")
    print("interpretazione, e questo script non la calcola (D1).")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit_dir", type=Path, help="la directory scritta da rq3_audit_sheet.py")
    parser.add_argument("--sheet", default="audit_sheet.md")
    parser.add_argument("--key", default="audit_key.csv")
    parser.add_argument(
        "--second",
        type=Path,
        default=None,
        help="il foglio del SECONDO codificatore, per l'accordo sul sottoinsieme (§5)",
    )
    parser.add_argument("--csv", type=Path, default=None, help="scrive le codifiche lette")
    args = parser.parse_args(argv)

    try:
        codings, untouched = parse_sheet(args.audit_dir / args.sheet)
        key = read_key(args.audit_dir / args.key)
        tables = cross(codings, key)
    except SheetError as exc:
        raise SystemExit(str(exc)) from exc

    report(tables, untouched, len(codings) + len(untouched))

    if args.second is not None:
        second, _ = parse_sheet(args.second)
        same, shared, disagreed = agreement(codings, second)
        print("\n--- doppia codifica (§5) ---")
        if not shared:
            print("  nessun blocco in comune fra i due fogli")
        else:
            print(f"  accordo grezzo  {same}/{shared} ({100 * same / shared:.0f}%)")
            if disagreed:
                print(f"  discordi        {', '.join(disagreed)}")
                print("  Sono questi a valere, non la percentuale: si guardano uno per uno.")

    if args.csv is not None:
        with args.csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ["blind_code", "verdetto", "primo_passo_sbagliato", "libro_consultato", "nota"]
            )
            for c in codings:
                writer.writerow(
                    [
                        c.blind_code,
                        c.verdict,
                        c.first_wrong_step,
                        "si" if c.consulted_reference else "no",
                        c.note,
                    ]
                )
        print(f"\nscritto {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
