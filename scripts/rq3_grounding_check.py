#!/usr/bin/env python3
"""Un'asserzione che porta un numero che il passo non ha scritto: quanto ne prende, e di che cosa.

    python scripts/rq3_grounding_check.py results/rq3_gal_final/<run_id> \\
        --coded codifiche/correttezza

**Perche' esiste.** La codifica a mano delle refutazioni (D103) trova che sui casi
difficili una refutazione e' piu' spesso una formalizzazione che non dice cio' che
il passo dice che un errore del modello. Due prompt per correggerlo (D106, D107)
hanno spostato i tipi vicini. Questo script prova l'altra strada: non riscrivere il
prompt, ma **controllare l'asserzione contro il testo**, senza nessun modello.

**La regola, fissata prima di guardare un solo esito.** Un'asserzione e' *non
ancorata* se uno dei numeri che porta non compare ne' nell'enunciato
dell'esercizio ne' negli enunciati dei passi scritti fino al suo, compreso. Un
numero e' una sequenza di cifre, con la parte decimale se c'e', che non sta
attaccata a una lettera o a un trattino basso (il 2 di `x2` o di `lambda_2` e' un
nome, non un numero). Niente eccezioni per 0 e 1: se servono, compaiono.

**Cosa NON fa.** Non cambia nessun verdetto della corsa (D85, D139). Dice che cosa
sarebbe successo se la regola, applicata prima del CAS, avesse mandato le
asserzioni non ancorate ad ABSTAINED: quante refutazioni sarebbero sparite, quante
certificazioni si sarebbero perse, e --- sulle asserzioni codificate a mano ---
quante delle refutazioni sparite erano formalizzazioni storte e quante errori veri.
Un controllo che nasconde errori veri e' peggio di nessun controllo.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
PROBLEMS = REPO / "eval_sets" / "gal" / "problems"

#: Il numero come la regola lo legge (vedi il docstring).
NUMBER = re.compile(r"(?<![A-Za-z_\d.])\d+(?:\.\d+)?(?![A-Za-z_\d])")

#: Campi dell'envelope che non portano matematica.
NOT_MATH = {"kind", "field", "type", "form_kind", "label"}


def numbers(text: str) -> set[str]:
    """I numeri di un testo, normalizzati (`2.0` e `2` sono lo stesso numero)."""
    found = set()
    for match in NUMBER.findall(text):
        value = match.rstrip("0").rstrip(".") if "." in match else match.lstrip("0") or "0"
        found.add(value)
    return found


def leaves(node: Any, key: str = "") -> Iterable[str]:
    """Ogni stringa matematica dell'envelope; i nomi dei simboli dichiarati esclusi."""
    if key in NOT_MATH or key == "symbols":
        return
    if isinstance(node, Mapping):
        for k, v in node.items():
            yield from leaves(v, str(k))
    elif isinstance(node, list | tuple):
        for v in node:
            yield from leaves(v, key)
    elif isinstance(node, str):
        yield node
    elif isinstance(node, int | float) and not isinstance(node, bool):
        yield str(node)


def ungrounded(claim: Mapping[str, Any], context: str) -> set[str]:
    """I numeri dell'asserzione che il contesto non contiene."""
    claimed: set[str] = set()
    for leaf in leaves(claim):
        claimed |= numbers(leaf)
    return claimed - numbers(context)


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _claim_result() -> Any:
    path = REPO / "scripts" / "rq3_claim_result.py"
    spec = importlib.util.spec_from_file_location("rq3_claim_result", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--coded", type=Path, help="cartella con claim_sheet.md e claim_key.csv")
    parser.add_argument("--show", action="store_true", help="stampa ogni refutazione presa")
    args = parser.parse_args(argv)

    steps: dict[str, dict[int, str]] = defaultdict(dict)
    for row in _read(args.run_dir / "steps_gal.csv"):
        steps[row["item_id"]][int(row["step_index"])] = row["statement"]
    stratum = {
        r["item_id"]: r["stratum"]
        for r in _read(args.run_dir / "correctness_gal.csv")
        if r["instrument"] == "cas"
    }

    flagged: dict[str, str] = {}
    table: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for row in _read(args.run_dir / "claims_gal.csv"):
        item, index = row["item_id"], int(row["step_index"])
        problem = (PROBLEMS / f"{item}.tex").read_text(encoding="utf-8")
        context = "\n".join([problem, *(steps[item][i] for i in sorted(steps[item]) if i <= index)])
        missing = ungrounded(json.loads(row["expression"]), context)
        key = (stratum[item], row["outcome"])
        table[key]["claims"] += 1
        if missing:
            table[key]["ungrounded"] += 1
            flagged[row["claim_id"]] = " ".join(sorted(missing, key=lambda n: (len(n), n)))
            if args.show and row["outcome"] == "refuted":
                print(f"{row['claim_id']} [{row['kind']}] manca {flagged[row['claim_id']]}")
                print(f"   passo: {row['statement'][:160]}")

    print("Asserzioni non ancorate, per strato ed esito del CAS (nessun totale fra strati, D1)")
    print(f"{'strato':<22}{'esito':<11}{'asserzioni':>11}{'non ancorate':>14}")
    for (s, outcome), counts in sorted(table.items()):
        print(f"{s:<22}{outcome:<11}{counts['claims']:>11}{counts['ungrounded']:>14}")

    if args.coded is not None:
        module = _claim_result()
        codings, _ = module._audit_result().parse_sheet(
            args.coded / "claim_sheet.md", module.VERDICTS
        )
        key = module.read_key(args.coded / "claim_key.csv")
        coded: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        for coding in codings:
            row = key[coding.blind_code]
            if row["cas_outcome"] != "refuted":
                continue
            bucket = coded[(row["stratum"], coding.verdict)]
            bucket["coded"] += 1
            bucket["ungrounded"] += row["claim_id"] in flagged
        print("\nSulle refutazioni codificate a mano (D103): quante la regola avrebbe preso")
        print(f"{'strato':<22}{'codifica':<16}{'codificate':>11}{'prese':>8}")
        for (s, verdict), counts in sorted(coded.items()):
            print(f"{s:<22}{verdict:<16}{counts['coded']:>11}{counts['ungrounded']:>8}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
