#!/usr/bin/env python3
"""Tre formalizzazioni dello stesso passo: quali verdetti reggono, quali certificazioni aggiungono.

    python scripts/rq3_agreement_check.py results/rq3_gal_final/<run_id> \\
        results/rq3_reformalise/<run_id> --coded codifiche/correttezza

**Le regole, scritte prima di leggere un solo campione.** Per ogni passo ci sono
tre formalizzazioni: A, quella della run, e B e C, rifatte da
`rq3_reformalise.py` sugli stessi passi. Due formalizzazioni *concordano* quando
hanno lo stesso tipo di asserzione e lo stesso esito deciso (verificato o
refutato); un'astensione, un errore o nessuna asserzione non concorda con niente.

* **Regola P, sui verdetti della run.** Un verdetto di A resta solo se almeno una
  fra B e C concorda con A. Altrimenti diventa un'astensione. P non aggiunge
  nessun verdetto: ne toglie soltanto.
* **Regola G, le certificazioni nuove.** Un passo che in A non ha un esito deciso
  diventa verificato se B e C sono entrambe verificate e dello stesso tipo. Solo
  verificato: un passo che B e C refutano insieme e' riportato a parte, mai
  contato, perche' una refutazione sbagliata e' il falso positivo da non
  aggiungere.

**Che cosa misura.** Sulle refutazioni codificate a mano (D103): quante P ne toglie
per categoria --- da togliere le formalizzazioni storte, da tenere gli errori veri.
Sulla run intera, per strato e mai fra strati (D1): i verdetti prima e dopo P, e le
certificazioni che G aggiunge. Le certificazioni nuove non hanno una codifica
umana: sono riportate come tali.

Non cambia nessun verdetto della run (D85).
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
DECIDED = ("verified", "refuted")

#: Una formalizzazione di un passo: (tipo, esito), o None se il passo non ne ha.
Form = tuple[str, str] | None
#: Un passo: (item, indice).
Step = tuple[str, int]


def agree(first: Form, second: Form) -> bool:
    return first is not None and second is not None and first == second and first[1] in DECIDED


def rule_p(a: Form, others: list[Form]) -> Form:
    """Il verdetto di A se almeno un'altra formalizzazione concorda; altrimenti astensione."""
    if a is None or a[1] not in DECIDED:
        return a
    if any(agree(a, other) for other in others):
        return a
    return (a[0], "abstained")


def rule_g(a: Form, others: list[Form]) -> bool:
    """Un passo senza esito deciso in A che le altre due certificano insieme."""
    if a is not None and a[1] in DECIDED:
        return False
    return (
        len(others) == 2
        and agree(others[0], others[1])
        and others[0] is not None
        and others[0][1] == "verified"
    )


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_run(run_dir: Path) -> tuple[dict[Step, Form], dict[str, str], set[Step]]:
    forms: dict[Step, Form] = {}
    for row in _read(run_dir / "claims_gal.csv"):
        key = (row["item_id"], int(row["step_index"]))
        forms[key] = (row["kind"], row["outcome"])
    stratum = {
        r["item_id"]: r["stratum"]
        for r in _read(run_dir / "correctness_gal.csv")
        if r["instrument"] == "cas"
    }
    steps = {(r["item_id"], int(r["step_index"])) for r in _read(run_dir / "steps_gal.csv")}
    return forms, stratum, steps


def load_samples(path: Path) -> tuple[dict[int, dict[tuple[str, int], Form]], set[str]]:
    by_sample: dict[int, dict[tuple[str, int], Form]] = defaultdict(dict)
    complete: dict[str, set[int]] = defaultdict(set)
    for line in (path / "samples.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if "error" in record:
            continue
        complete[record["item_id"]].add(record["sample"])
        for claim in record["claims"]:
            key = (record["item_id"], claim["step_index"])
            by_sample[record["sample"]][key] = (claim["kind"], claim["outcome"])
    samples = sorted({s for found in complete.values() for s in found})
    items = {item for item, found in complete.items() if found == set(samples)}
    return dict(by_sample), items


def apply_rules(
    forms: dict[Step, Form],
    stratum: dict[str, str],
    steps: set[Step],
    by_sample: dict[int, dict[Step, Form]],
    items: set[str],
) -> tuple[
    dict[str, Counter[str]], dict[str, Counter[str]], dict[str, Counter[str]], dict[Step, bool]
]:
    """Le due regole su ogni passo: i conteggi prima e dopo P, i guadagni di G, e per
    ogni verdetto deciso di A se P lo tiene."""
    samples = sorted(by_sample)
    before: dict[str, Counter[str]] = defaultdict(Counter)
    after: dict[str, Counter[str]] = defaultdict(Counter)
    gained: dict[str, Counter[str]] = defaultdict(Counter)
    kept: dict[tuple[str, int], bool] = {}
    for key in sorted(steps):
        item, _ = key
        if item not in items:
            continue
        s = stratum[item]
        a = forms.get(key)
        others = [by_sample[n].get(key) for n in samples]
        if a is not None:
            before[s][a[1]] += 1
            p = rule_p(a, others)
            assert p is not None
            after[s][p[1]] += 1
            if a[1] in DECIDED:
                kept[key] = p[1] == a[1]
        if rule_g(a, others):
            gained[s]["verified"] += 1
        elif (
            (a is None or a[1] not in DECIDED)
            and agree(others[0], others[1])
            and others[0] is not None
            and others[0][1] == "refuted"
        ):
            gained[s]["refuted_not_counted"] += 1

    return before, after, gained, kept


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
    parser.add_argument("samples_dir", type=Path)
    parser.add_argument("--coded", type=Path)
    args = parser.parse_args(argv)

    forms, stratum, steps = load_run(args.run_dir)
    by_sample, items = load_samples(args.samples_dir)
    samples = sorted(by_sample)
    if len(samples) != 2:
        raise SystemExit(f"le regole chiedono due campioni, ne trovo {len(samples)}")
    print(f"item con tutti i campioni: {len(items)} su {len({i for i, _ in steps})}")

    before, after, gained, kept = apply_rules(forms, stratum, steps, by_sample, items)
    print("\nVerdetti della run prima e dopo la regola P, per strato (nessun totale, D1)")
    print(f"{'strato':<22}{'esito':<11}{'prima':>7}{'dopo':>7}")
    for s in sorted(before):
        for outcome in ("verified", "refuted", "abstained", "error"):
            print(f"{s:<22}{outcome:<11}{before[s][outcome]:>7}{after[s][outcome]:>7}")
    print("\nPassi senza esito deciso nella run che B e C decidono insieme (regola G)")
    for s in sorted(gained):
        print(
            f"{s:<22}certificati nuovi {gained[s]['verified']:>4}   "
            f"refutati insieme, non contati {gained[s]['refuted_not_counted']:>4}"
        )

    if args.coded is not None:
        module = _claim_result()
        codings, _ = module._audit_result().parse_sheet(
            args.coded / "claim_sheet.md", module.VERDICTS
        )
        key_rows = module.read_key(args.coded / "claim_key.csv")
        table: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
        for coding in codings:
            row = key_rows[coding.blind_code]
            step = (row["item_id"], int(row["step_index"]))
            if row["item_id"] not in items or step not in kept:
                continue
            bucket = table[(row["stratum"], row["cas_outcome"], coding.verdict)]
            bucket["coded"] += 1
            bucket["removed"] += not kept[step]
        print("\nSulle asserzioni codificate a mano (D103): quanti verdetti P toglie")
        print(f"{'strato':<22}{'esito CAS':<10}{'codifica':<16}{'codificate':>11}{'tolti':>7}")
        for (s, outcome, verdict), counts in sorted(table.items()):
            print(f"{s:<22}{outcome:<10}{verdict:<16}{counts['coded']:>11}{counts['removed']:>7}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
