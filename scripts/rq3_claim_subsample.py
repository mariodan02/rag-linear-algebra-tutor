#!/usr/bin/env python3
"""Il campione umano: solo cio' che nessun conto chiude, piu' i controlli (D94).

    python scripts/rq3_claim_subsample.py ~/.rq3_archivio/censimento_asserzioni \\
        --coding codifica_modello_claim.csv --out codifiche/correttezza --controls 10

**Perche' esiste.** Il censimento a livello di asserzione ha 251 blocchi, e D94
ha stabilito due cose: la codifica di un modello non e' affidabile a quel livello,
e per molti tipi di asserzione chi ha ragione fra codificatore e CAS si stabilisce
rifacendo il conto (`rq3_claim_crosscheck.py`). Una persona serve quindi solo dove
quel conto **non arriva**. Il primo foglio umano era stato costruito prima di
saperlo, e 49 dei suoi 59 blocchi erano gia' chiusi.

**Cosa sceglie.** Tre gruppi, uniti:

* le **discordanze non decise** fra codificatore e CAS --- oggi geometria con piu'
  rappresentazioni dello stesso oggetto;
* i **controlli incrociati falliti**, che non sono verdetti;
* le asserzioni che il codificatore ha marcato **«il passo non afferma
  questo»**. Le ha segnalate uno strumento che D94 ha mostrato inaffidabile, e
  proprio per questo sono candidate da far confermare, non risultati.

**Piu' controlli sorteggiati dal resto del censimento, con seme registrato.** Un
foglio di sole asserzioni sospette dice a chi codifica che ogni blocco e' sospetto,
e smette di essere cieco --- la stessa ragione per cui `rq3_audit_sheet.py`
rifiuta un censimento senza controlli.

**Il motivo di ogni blocco sta nella CHIAVE, colonna `selection_reason`**, e non
in un file a parte: un file che dicesse quali blocchi sono controlli toglierebbe
la cecita' a chi lo apre. La chiave e' gia' il file da non aprire prima di
codificare.

**I codici sono quelli del censimento.** E' la condizione perche' la codifica
umana si confronti con quella del modello (`rq3_claim_result.py --second`, che
lo verifica).

**Non sovrascrive lavoro fatto.** Se il foglio di destinazione ha anche una sola
casella spuntata, si ferma.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import random
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType

REPO = Path(__file__).resolve().parent.parent
_SRC = REPO / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from linalg_rag.safety import assert_not_versioned  # noqa: E402

_BLOCK = re.compile(r"^## ([A-Z]\d{4})\s*$", re.M)
_TICKED = re.compile(r"^\s*-\s*\[[xX]\]", re.M)

UNDECIDED = "discordanza non decisa dal conto"
FAILED = "controllo incrociato fallito"
MISFORMALISED = "segnalata «il passo non afferma questo»"
CONTROL = "controllo sorteggiato"


def _crosscheck() -> ModuleType:
    path = REPO / "scripts" / "rq3_claim_crosscheck.py"
    spec = importlib.util.spec_from_file_location("rq3_claim_crosscheck", path)
    if spec is None or spec.loader is None:  # pragma: no cover - percorso fisso
        raise SystemExit(f"non riesco a caricare {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _rows(path: Path) -> list[dict[str, str]]:
    csv.field_size_limit(10**7)
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def reasons(
    key: Mapping[str, Mapping[str, str]],
    coding: Mapping[str, Mapping[str, str]],
    claims: Mapping[tuple[str, str], Mapping[str, str]],
) -> dict[str, str]:
    """Il motivo per cui ogni blocco richiede una persona. Assente = non la richiede.

    Un blocco con piu' motivi ne tiene uno, nell'ordine in cui pesano: un
    controllo fallito prima di una discordanza non decisa, e quella prima di una
    segnalazione del codificatore.
    """
    check = _crosscheck()
    chosen: dict[str, str] = {}
    for code, row in key.items():
        verdict = coding.get(code, {}).get("verdetto", "")
        if check.classify(row["cas_outcome"], verdict, True) is not None:
            claim_row = claims[(row["item_id"], row["claim_id"])]
            try:
                decided = check.decide(json.loads(claim_row["expression"]))
                if check.classify(row["cas_outcome"], verdict, decided) == check.UNDECIDED:
                    chosen[code] = UNDECIDED
            except Exception:
                chosen[code] = FAILED
        if code not in chosen and verdict == "non lo afferma":
            chosen[code] = MISFORMALISED
    return chosen


def controls(candidates: list[str], count: int, seed: int) -> list[str]:
    """Controlli sorteggiati, deterministici dato il seme."""
    pool = sorted(candidates)
    if count > len(pool):
        raise SystemExit(f"servono {count} controlli e il resto del censimento ne ha {len(pool)}")
    return sorted(random.Random(seed).sample(pool, count))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "census", type=Path, help="la directory del censimento (claim_sheet.md, claim_key.csv)"
    )
    parser.add_argument("--coding", required=True, help="il CSV della codifica del modello")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--controls", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260911)
    parser.add_argument("--claims", type=Path, default=None)
    args = parser.parse_args(argv)

    out = assert_not_versioned(args.out, reason="GAL problem statements (corpus text)")
    target = out / "claim_sheet.md"
    if target.is_file() and _TICKED.search(target.read_text(encoding="utf-8")):
        raise SystemExit(
            f"{target} ha gia' caselle spuntate: e' lavoro fatto, e questo script non lo "
            "sovrascrive. Spostalo o scegli un'altra --out."
        )

    key = {row["blind_code"]: row for row in _rows(args.census / "claim_key.csv")}
    coding_path = Path(args.coding)
    coding = {
        row["blind_code"]: row
        for row in _rows(coding_path if coding_path.is_absolute() else args.census / coding_path)
    }
    run_dirs = {row["run_dir"] for row in key.values()}
    if args.claims is None and len(run_dirs) != 1:
        raise SystemExit(f"la chiave nomina {len(run_dirs)} corse: indica --claims")
    claims_path = args.claims or (REPO / next(iter(run_dirs)) / "claims_gal.csv")
    claims = {(row["item_id"], row["claim_id"]): row for row in _rows(claims_path)}

    chosen = reasons(key, coding, claims)
    for code in controls([c for c in key if c not in chosen], args.controls, args.seed):
        chosen[code] = CONTROL

    sheet = (args.census / "claim_sheet.md").read_text(encoding="utf-8")
    marks = list(_BLOCK.finditer(sheet))
    head = sheet[: marks[0].start()]
    blocks = [
        sheet[mark.start() : (marks[i + 1].start() if i + 1 < len(marks) else len(sheet))]
        for i, mark in enumerate(marks)
        if mark.group(1) in chosen
    ]
    if len(blocks) != len(chosen):
        raise SystemExit(f"{len(chosen)} codici scelti e {len(blocks)} blocchi trovati nel foglio")

    out.mkdir(parents=True, exist_ok=True)
    target.write_text(head + "".join(blocks), encoding="utf-8")
    fields = [*next(iter(key.values())).keys(), "selection_reason", "selection_seed"]
    with (out / "claim_key.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for code in sorted(chosen):
            writer.writerow(
                {**key[code], "selection_reason": chosen[code], "selection_seed": args.seed}
            )

    counts: dict[str, int] = {}
    for reason in chosen.values():
        counts[reason] = counts.get(reason, 0) + 1
    print(f"{len(blocks)} blocchi -> {target}")
    for reason in (UNDECIDED, FAILED, MISFORMALISED, CONTROL):
        print(f"  {counts.get(reason, 0):3d}  {reason}")
    print("I motivi stanno nella chiave: non aprirla prima di aver codificato.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
