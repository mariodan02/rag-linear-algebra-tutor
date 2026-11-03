#!/usr/bin/env python3
"""La scheda dell'aderenza al metodo del libro (D142), cieca sul braccio, e la sua chiave.

    python scripts/method_sheet.py --out ~/codifica-metodo/run \\
        --pair nemotron <checkpoint senza retrieval> <checkpoint con retrieval> \\
        --pair llama <checkpoint senza retrieval> <checkpoint con retrieval>

    # la validazione: 20 item, fra quelli della run, nei due bracci di Nemotron
    python scripts/method_sheet.py --out ~/codifica-metodo/validazione --n 20 \\
        --keep nemotron --pair nemotron <senza> <con> --pair llama <senza> <con>

**La domanda è una**: la soluzione generata usa lo stesso metodo della soluzione
svolta del libro? Per rispondere servono tre testi --- il problema, la soluzione
del libro, i passi generati --- e nient'altro: né il braccio, né la coppia, né un
verdetto del CAS o del giudice di correttezza.

**Quattro file**, sotto una destinazione che non deve essere versionata (i testi
sono derivati dal libro, D47):

* `scheda_metodo.md` --- i tre testi per esteso, un blocco per soluzione, in
  ordine mescolato. È ciò che legge l'autore;
* `ingressi_metodo.jsonl` --- gli stessi tre testi per codice, per il giudice;
* `codifica_metodo.csv` --- una riga per soluzione, da riempire: `verdict` fra
  `same`, `different` e `not_comparable`;
* `chiave_metodo.csv` --- codice cieco → item, coppia, braccio, run. Serve
  **dopo**.

**Quali item.** Quelli con una soluzione del libro e con una soluzione in
entrambi i bracci di ogni coppia data, così il confronto è appaiato. Con `--n`
se ne sorteggiano `n` sotto il seme, senza strati: D142 non stratifica. Con
`--keep` si scrivono solo i bracci di una coppia, ma gli item restano quelli
comuni a tutte: la validazione deve cadere su soluzioni che la run giudica.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections.abc import Sequence
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from didactic_sheet import _write_csv, readable, returned_steps  # noqa: E402

from linalg_rag.safety import assert_not_versioned  # noqa: E402

csv.field_size_limit(10**7)

#: Il seme del sorteggio di validazione, scritto in D142 prima di ogni run.
SEED = 20261021
ARMS = ("no_retrieval", "retrieval")
VERDICTS = ("same", "different", "not_comparable")
KEY_COLUMNS = ("blind_code", "item_id", "pair", "arm", "run_dir", "seed", "n_steps")
CODE_COLUMNS = ("blind_code", "verdict", "book_method", "solution_method", "note")


def common_items(
    runs: dict[tuple[str, str], dict[str, list[str]]], with_book: set[str]
) -> list[str]:
    """Gli item che ogni braccio di ogni coppia ha risolto e che il libro risolve."""
    found = set(with_book)
    for steps in runs.values():
        found &= set(steps)
    return sorted(found)


def sheet_block(code: str, problem: str, book: str, steps: Sequence[str]) -> str:
    """Una soluzione: problema, soluzione del libro, passi generati. **Nessun braccio.**"""
    lines = [f"## {code}", "", "**Problema**", "", problem.strip(), ""]
    lines += ["**Soluzione del libro**", "", book.strip(), "", "**Soluzione generata**", ""]
    lines += [f"{number}. {statement.strip()}" for number, statement in enumerate(steps, 1)]
    lines += ["", "*Stesso metodo del libro?* same · different · not_comparable", "", "---", ""]
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair",
        nargs=3,
        action="append",
        required=True,
        metavar=("NAME", "NO_RETRIEVAL", "RETRIEVAL"),
        help="a generator and its two runs (checkpoint .jsonl or run directory)",
    )
    parser.add_argument("--out", type=Path, required=True, help="directory (must be unversioned)")
    parser.add_argument("--n", type=int, default=None, help="items to draw; default every item")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--keep",
        default=None,
        help="write only this pair's arms; the items are still those common to every pair",
    )
    parser.add_argument("--items", type=Path, default=REPO / "eval_sets/gal/items.yaml")
    parser.add_argument("--content-root", type=Path, default=REPO / "eval_sets/gal")
    return parser


def main(argv: list[str] | None = None) -> int:
    from linalg_rag.evaluation.gal_evalset import load_gal_items
    from linalg_rag.evaluation.gal_harness import load_problem_text

    args = _parser().parse_args(argv)
    items = {item.item_id: item for item in load_gal_items(args.items)}
    runs = {
        (name, arm): returned_steps(Path(path))[0]
        for name, *paths in args.pair
        for arm, path in zip(ARMS, paths, strict=True)
    }
    sources = {
        (name, arm): path
        for name, *paths in args.pair
        for arm, path in zip(ARMS, paths, strict=True)
    }
    with_book = {i for i, item in items.items() if item.reference_solution_ref is not None}
    chosen = common_items(runs, with_book)
    if args.n is not None:
        chosen = sorted(random.Random(args.seed).sample(chosen, args.n))
    kept = [key for key in runs if args.keep is None or key[0] == args.keep]
    mixed = [(item_id, key) for item_id in chosen for key in kept]
    random.Random(args.seed).shuffle(mixed)

    args.out.mkdir(parents=True, exist_ok=True)
    targets = {
        name: assert_not_versioned(args.out / name, reason="method adherence sheet")
        for name in (
            "scheda_metodo.md",
            "ingressi_metodo.jsonl",
            "codifica_metodo.csv",
            "chiave_metodo.csv",
        )
    }
    blocks, inputs, codes, keys = [], [], [], []
    for position, (item_id, (pair, arm)) in enumerate(mixed, 1):
        code, item = f"M{position:04d}", items[item_id]
        problem = readable(load_problem_text(item, args.content_root))
        assert item.reference_solution_ref is not None
        book = readable(
            item.reference_solution_ref.resolve(args.content_root).read_text(encoding="utf-8")
        )
        steps = runs[(pair, arm)][item_id]
        blocks.append(sheet_block(code, problem, book, steps))
        inputs.append({"code": code, "problem": problem, "book": book, "steps": steps})
        codes.append(dict.fromkeys(CODE_COLUMNS, "") | {"blind_code": code})
        keys.append(
            {
                "blind_code": code,
                "item_id": item_id,
                "pair": pair,
                "arm": arm,
                "run_dir": sources[(pair, arm)],
                "seed": args.seed,
                "n_steps": len(steps),
            }
        )
    header = (
        "# Aderenza al metodo del libro (D142)\n\n"
        "Per ogni soluzione: usa lo stesso metodo della soluzione del libro? Si scrive "
        "`same`, `different` o `not_comparable` in `codifica_metodo.csv`, con i due "
        "metodi in poche parole. La correttezza NON si giudica qui.\n\n"
    )
    targets["scheda_metodo.md"].write_text(header + "\n".join(blocks), encoding="utf-8")
    targets["ingressi_metodo.jsonl"].write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in inputs),
        encoding="utf-8",
    )
    _write_csv(targets["codifica_metodo.csv"], codes, CODE_COLUMNS)
    _write_csv(targets["chiave_metodo.csv"], keys, KEY_COLUMNS)
    print(f"{len(chosen)} item x {len(kept)} bracci = {len(keys)} soluzioni, seme {args.seed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
