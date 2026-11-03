#!/usr/bin/env python3
"""Una codifica in CSV, riportata sul foglio che l'incrocio sa leggere.

    python scripts/rq3_audit_fill.py \\
        ~/.rq3_archivio/audit_soluzioni_superato/audit_sheet_160_con_libro.md \\
        --coding ~/.rq3_archivio/audit_soluzioni_superato/codifica_modello.csv \\
        --out ~/.rq3_archivio/audit_soluzioni_superato/foglio_modello.md

**Perche' esiste.** `rq3_audit_result.py` legge il markdown **compilato** e non un
CSV, per una ragione che resta valida: chiedere a chi codifica di riempire un CSV
accanto al foglio invita un errore di trascrizione, e a valle un errore di
trascrizione e' indistinguibile da un giudizio. Ma una codifica prodotta da un
programma (`rq3_audit_model.py`, D90) nasce gia' in CSV, e trascriverla a mano
sarebbe l'errore che quella regola evita.

Quindi la trascrizione la fa uno script versionato, in un verso solo: dal CSV al
foglio, mai il contrario. Il foglio resta la forma canonica che l'incrocio legge,
e nessun numero passa da un heredoc.

**Non inventa spunte.** Un blocco che il CSV non nomina resta **vuoto**, ed e' la
differenza fra un dato e la sua assenza: `rq3_audit_result.py` conta i blocchi
non toccati a parte e si rifiuta di riportare un tasso su una codifica parziale.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

#: `A` per il foglio a livello di soluzione, `C` per quello a livello di
#: asserzione (D92). Una lettera sola non basta piu', e la regex che la fissava
#: avrebbe restituito un foglio delle asserzioni intatto con "0 blocchi spuntati".
_BLOCK = re.compile(r"^## ([A-Z]\d{4})\s*$", re.M)

CORRECT = "corretta"
WRONG = "sbagliata"
UNSURE = "non so decidere"

_BOXES = {
    CORRECT: "- [ ] la soluzione e' corretta",
    UNSURE: "- [ ] non so decidere",
}
_WRONG_BOX = "- [ ] e' sbagliata; primo passo sbagliato: ______"

#: Il foglio delle asserzioni: verdetto -> inizio della casella. Per inizio e non
#: per riga intera, perche' la terza casella porta una spiegazione tra parentesi
#: che non e' parte del verdetto. I nomi sono quelli di `rq3_claim_result.py`.
_CLAIM_BOXES = {
    "vera": "- [ ] l'asserzione e' vera",
    "falsa": "- [ ] l'asserzione e' falsa",
    "non lo afferma": "- [ ] il passo non afferma questo",
    UNSURE: "- [ ] non so decidere",
}
_CONSULTED = "- [ ] ho consultato la soluzione del libro"


def _tick_claim(block: str, code: str, verdict: str) -> str:
    """Spunta la casella del foglio delle asserzioni che comincia per quel verdetto."""
    prefix = _CLAIM_BOXES.get(verdict)
    if prefix is None:
        raise SystemExit(f"{code}: verdetto {verdict!r} fuori dai quattro ammessi")
    index = block.find(prefix)
    if index < 0:
        raise SystemExit(f"{code}: la casella {prefix!r} non c'e' --- e' il foglio giusto?")
    return block[:index] + prefix.replace("[ ]", "[x]", 1) + block[index + len(prefix) :]


def fill(sheet: str, codings: dict[str, dict[str, str]], task: str = "solution") -> tuple[str, int]:
    """Il foglio con le spunte, e quanti blocchi ne hanno ricevuta una."""
    marks = list(_BLOCK.finditer(sheet))
    out: list[str] = []
    previous = 0
    filled = 0
    for index, mark in enumerate(marks):
        end = marks[index + 1].start() if index + 1 < len(marks) else len(sheet)
        block = sheet[mark.end() : end]
        row = codings.get(mark.group(1))
        if row is not None:
            verdict = row["verdetto"].strip()
            if task == "claim":
                block = _tick_claim(block, mark.group(1), verdict)
            elif verdict == WRONG:
                step = row.get("primo_passo_sbagliato", "").strip() or "?"
                block = block.replace(
                    _WRONG_BOX, f"- [x] e' sbagliata; primo passo sbagliato: {step}", 1
                )
            elif verdict in _BOXES:
                block = block.replace(_BOXES[verdict], _BOXES[verdict].replace("[ ]", "[x]"), 1)
            else:
                raise SystemExit(f"{mark.group(1)}: verdetto {verdict!r} fuori dai tre ammessi")
            if row.get("libro_consultato", "").strip().lower() in {"si", "sì", "yes", "true"}:
                block = block.replace(_CONSULTED, _CONSULTED.replace("[ ]", "[x]"), 1)
            note = row.get("nota", "").replace("\n", " ").strip()
            if note:
                block = block.replace("\nnote: \n", f"\nnote: {note}\n", 1)
            filled += 1
        out.append(sheet[previous : mark.end()] + block)
        previous = end
    out.append(sheet[previous:])
    return "".join(out), filled


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sheet", type=Path, help="il foglio CIECO, non compilato")
    parser.add_argument("--coding", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", choices=("solution", "claim"), default="solution")
    args = parser.parse_args(argv)

    with args.coding.open(encoding="utf-8", newline="") as handle:
        codings = {row["blind_code"]: row for row in csv.DictReader(handle)}
    text, filled = fill(args.sheet.read_text(encoding="utf-8"), codings, args.task)
    args.out.write_text(text, encoding="utf-8")
    total = len(_BLOCK.findall(text))
    print(f"{filled}/{total} blocchi spuntati -> {args.out}")
    if filled < total:
        print(f"{total - filled} restano vuoti: nessuno li ha codificati, e non sono 'non so'.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
