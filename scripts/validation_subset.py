#!/usr/bin/env python3
"""Le dieci soluzioni che l'autore codifica alla cieca per validare gli strumenti (D129).

    python scripts/validation_subset.py --didactic codifiche/didattica \\
        --alignment codifiche/allineamento --out codifiche/validazione

**Perché.** D129 affida le tre codifiche di D123 e D124 a strumenti automatici e
le valida su un sottoinsieme codificato a mano: cinque item sorteggiati fra i
trenta del campione, con il seme dichiarato, e le loro soluzioni nei due bracci.
L'accordo fra l'autore e lo strumento è la cifra che rende difendibile ogni altra
cifra del capitolo 10, quindi il sottoinsieme non si sceglie: si sorteggia, e il
sorteggio si rifà identico da chiunque.

**Resta cieco, anche verso chi ha visto la chiave.** Si copiano i fogli già
generati, filtrati, ma con **codici nuovi** (V01…V10) assegnati in un ordine
mescolato col seme: i codici S del campione sono passati una volta per un terminale
insieme al braccio che li ha scritti (2026-09-27), e un codice visto accanto al suo
braccio non è più cieco. La corrispondenza fra codici nuovi e vecchi sta in
`chiave_codici.csv`, fuori dalle due cartelle che la pagina legge. La pagina si costruisce con
`coding_page.py`, che non legge mai le chiavi. Le risposte degli strumenti non
passano di qui: stanno altrove, e l'autore non le apre prima di aver consegnato
la sua codifica (D129).
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import random
import re
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

REPO = Path(__file__).resolve().parent.parent

#: D129: cinque item fra i trenta, seme dichiarato prima del sorteggio.
ITEMS = 5
SEED = 20260927

_BLOCK = re.compile(r"^## (S\d+)\s*$", re.MULTILINE)


def _module(name: str) -> ModuleType:
    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def write_csv(path: Path, columns: Sequence[str], rows: Sequence[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def draw(key: Sequence[dict[str, str]], items: int = ITEMS, seed: int = SEED) -> list[str]:
    """I codici ciechi delle soluzioni dei cinque item sorteggiati, nell'ordine del foglio.

    Si sorteggiano gli ITEM, non le soluzioni: ognuno porta le sue due soluzioni,
    una per braccio, così l'accordo si misura su entrambi i bracci allo stesso modo.
    """
    pool = sorted({row["item_id"] for row in key})
    if items > len(pool):
        raise SystemExit(f"{items} item richiesti, il campione ne ha {len(pool)}")
    chosen = set(random.Random(seed).sample(pool, items))
    return [row["blind_code"] for row in key if row["item_id"] in chosen]


def relabel(codes: Sequence[str], seed: int = SEED) -> dict[str, str]:
    """Codici nuovi, V01…, assegnati alle soluzioni in un ordine mescolato."""
    shuffled = list(codes)
    random.Random(seed + 1).shuffle(shuffled)
    return {old: f"V{index:02d}" for index, old in enumerate(shuffled, 1)}


def filter_sheet(text: str, codes: set[str]) -> str:
    """Il foglio .md con la sua intestazione e i soli blocchi scelti."""
    matches = list(_BLOCK.finditer(text))
    if not matches:
        raise SystemExit("il foglio non ha blocchi `## S…`")
    kept = [text[: matches[0].start()]]
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        if match.group(1) in codes:
            kept.append(text[match.start() : end])
    return "".join(kept)


def renamed_sheet(text: str, new: dict[str, str]) -> str:
    """Il foglio filtrato, con i blocchi nell'ordine dei codici nuovi e rinominati."""
    matches = list(_BLOCK.finditer(text))
    head = text[: matches[0].start()]
    blocks = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        if match.group(1) in new:
            body = text[match.end() : end].rstrip("\n")
            blocks[new[match.group(1)]] = f"## {new[match.group(1)]}\n{body}\n\n"
    return head + "".join(blocks[code] for code in sorted(blocks))


def copy_filtered(source: Path, target: Path, new: dict[str, str]) -> None:
    """Ogni foglio e ogni .csv di codifica, ridotto ai codici scelti e rinominato.

    Le chiavi (`chiave_*.csv`) non si copiano: dicono il braccio, e stanno solo in
    `chiave_codici.csv`, fuori dalle cartelle che la pagina legge.
    """
    target.mkdir(parents=True, exist_ok=True)
    for path in sorted(source.iterdir()):
        if path.suffix == ".md":
            (target / path.name).write_text(
                renamed_sheet(filter_sheet(path.read_text(encoding="utf-8"), set(new)), new),
                encoding="utf-8",
            )
        elif path.suffix == ".csv" and not path.name.startswith("chiave_"):
            columns, rows = read_csv(path)
            kept = [
                dict(r, blind_code=new[r["blind_code"]]) for r in rows if r["blind_code"] in new
            ]
            kept.sort(key=lambda r: r["blind_code"])
            write_csv(target / path.name, columns, kept)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--didactic", type=Path, required=True)
    parser.add_argument("--alignment", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    _, didactic_key = read_csv(args.didactic / "chiave_didattica.csv")
    _, alignment_key = read_csv(args.alignment / "chiave_allineamento.csv")
    item_of = {row["blind_code"]: row["item_id"] for row in didactic_key}
    if any(item_of.get(row["blind_code"]) != row["item_id"] for row in alignment_key):
        raise SystemExit("le due chiavi non danno lo stesso item allo stesso codice (D124)")
    codes = draw(didactic_key)
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} esiste e non è vuota: non si sovrascrive una codifica")
    new = relabel(codes)
    copy_filtered(args.didactic, args.out / "didattica", new)
    copy_filtered(args.alignment, args.out / "allineamento", new)
    write_csv(
        args.out / "chiave_codici.csv",
        ["codice_validazione", "blind_code", "item_id"],
        [
            {"codice_validazione": v, "blind_code": old, "item_id": item_of[old]}
            for old, v in sorted(new.items(), key=lambda pair: pair[1])
        ],
    )
    katex = args.didactic.parent / "katex"
    if katex.is_dir():
        shutil.copytree(katex, args.out / "katex")
    page = _module("coding_page")
    page.main(
        [
            "--didactic",
            str(args.out / "didattica"),
            "--alignment",
            str(args.out / "allineamento"),
            "--out",
            str(args.out / "codifica.html"),
        ]
    )
    # Solo il conteggio: i codici accanto a qualunque altra informazione, su un
    # terminale che l'autore può vedere, sono ciò che questo script evita.
    print(f"seme {SEED}, {ITEMS} item, {len(codes)} soluzioni, codici V01-V{len(codes):02d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
