#!/usr/bin/env python3
"""Allineamento e didattica sulle run di RQ1, RQ2, RQ4 e RQ5, letti come D144 li firma.

    python scripts/d144_result.py ~/.cache/linalg-rag/d144 \\
        ~/.cache/linalg-rag/d144_cluster/uscite ~/.cache/linalg-rag/d144_uscite \\
        --validation ~/.cache/linalg-rag/metodo/validazione --out results/d144

**Che cosa legge.** Per ogni configurazione, le chiavi delle due schede
(`<conf>/didattica/chiave_didattica.csv`, `<conf>/allineamento/chiave_allineamento.csv`),
che sciolgono il codice cieco nell'item; le uscite dei giudici del cluster
(`<conf>/didattica`, `<conf>/programma`, `metodo/<gruppo>`); le uscite delle regole
locali (`<conf>/notazione`, `<conf>/attribuzione`). La configurazione di una
soluzione del metodo si riconosce dal checkpoint che la chiave nomina.

**Quattro sì/no per soluzione** (D144):

* notazione: nessuna violazione delle convenzioni diverse dalle matrici; una
  convenzione che le regole non decidono lascia la soluzione senza esito, se non
  ne viola già un'altra. Le matrici si contano a parte;
* programma: ogni invocazione trovata ha una voce del checklist (una soluzione di
  sola aritmetica non ne ha, e vale sì);
* didattica: la maggioranza stretta dei passi giudicati dice perché (`strategy`);
* metodo: `same`; `not_comparable` resta fuori come un verdetto mancante.

**Che cosa scrive.** Le quote per configurazione con ogni denominatore; i
ventiquattro McNemar firmati (RQ1, RQ4, RQ5) sugli item decisi da entrambi i
lati; le discordanze di RQ2 senza valore p (D144 non lo firma); D142 ricalcolata
con il giudice del cluster e l'accordo con la codifica dell'autore. Lo script
stampa le cifre e non decide nulla.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import importlib.util
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

REPO = Path(__file__).resolve().parent.parent
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

EXPERIMENT_ID = "d144_alignment"
MEASURES = ("notation", "syllabus", "didactic", "method")
MATRIX = "matrix_round_delimiters"

#: I confronti firmati in D144: (domanda, sinistra, destra).
PRIMARY = (
    *(
        ("RQ1", f"rq1_unit_{arm}", "rq1_baseline_fixed")
        for arm in ("atomic", "couples", "overflow")
    ),
    ("RQ4", "rq4_book_order", "rq5_nemotron_ret"),
    ("RQ5", "rq5_small_open_noret", "rq5_commercial_noret"),
    ("RQ5", "rq5_small_open_ret", "rq5_commercial_ret"),
)
#: Letti senza valore p.
DESCRIPTIVE = (("RQ2", "rq2_loop", "rq2_control"),)
#: Tre configurazioni che hanno restituito le stesse soluzioni: quanto un giudice
#: cambia esito sullo stesso ingresso (lo script controlla che lo siano davvero).
REPLICAS = ("rq1_baseline_fixed", "rq2_control", "rq5_nemotron_ret")

RATE_COLUMNS = ["config", "measure", "solutions", "decided", "yes", "share", "undecided"]
REPEAT_COLUMNS = ["measure", "first", "second", "both", "disagree"]
TEST_COLUMNS = ["question", "measure", "left", "right", "both", "only_left", "only_right", "p"]
EXTRA_COLUMNS = [
    "config",
    "matrix_applicable",
    "matrix_conforming",
    "invocations",
    "invocations_without_entry",
    "attribution_solutions",
    "attributed",
]

Values = dict[str, int | None]


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def items_of(key_path: Path) -> dict[str, str]:
    """Codice cieco → item."""
    return {row["blind_code"]: row["item_id"] for row in _read(key_path)}


def run_dir_of(sheets: Path, config: str) -> str:
    dirs = {row["run_dir"] for row in _read(sheets / config / "didattica" / "chiave_didattica.csv")}
    if len(dirs) != 1:
        raise SystemExit(f"{config}: la chiave nomina {len(dirs)} checkpoint")
    return dirs.pop()


def notation(key: Mapping[str, str], marks: Sequence[Mapping[str, str]]) -> tuple[Values, int, int]:
    """Il sì/no senza matrici per item, e le matrici: applicabili, conformi."""
    seen: dict[str, list[str]] = defaultdict(list)
    applicable = conforming = 0
    for row in marks:
        if row["criterion"] == MATRIX:
            applicable += row["value"] in ("conforme", "non_conforme")
            conforming += row["value"] == "conforme"
            continue
        seen[row["blind_code"]].append(row["value"])
    out: Values = {}
    for code, item in key.items():
        values = seen.get(code, [])
        if "non_conforme" in values:
            out[item] = 0
        elif "" in values:
            out[item] = None
        else:
            out[item] = 1
    return out, applicable, conforming


def syllabus(key: Mapping[str, str], rows: Sequence[Mapping[str, str]]) -> tuple[Values, int, int]:
    """Il sì/no per item, e le invocazioni: tutte, senza voce."""
    by_code: dict[str, list[Mapping[str, str]]] = defaultdict(list)
    for row in rows:
        by_code[row["blind_code"]].append(row)
    out: Values = {}
    invocations = without = 0
    for code, item in key.items():
        found = by_code.get(code, [])
        if not found or any(r["note"].startswith("indeciso") for r in found):
            out[item] = None
            continue
        flags = [r["in_checklist"] for r in found if r["in_checklist"] in ("0", "1")]
        invocations += len(flags)
        without += flags.count("0")
        out[item] = int("0" not in flags)
    return out, invocations, without


def didactic(key: Mapping[str, str], marks: Sequence[Mapping[str, str]], majority: Any) -> Values:
    steps: dict[str, list[int]] = defaultdict(list)
    for row in marks:
        if row["indicator"] == "strategy" and row["value"] in ("0", "1"):
            steps[row["blind_code"]].append(int(row["value"]))
    return {item: (majority(steps[c]) if steps.get(c) else None) for c, item in key.items()}


def method(
    found: Mapping[tuple[str, str, str], str],
    key_rows: Sequence[Mapping[str, str]],
    by_dir: Mapping[str, str],
) -> dict[str, Values]:
    """Configurazione → item → sì/no, dai verdetti di un gruppo e dal checkpoint della chiave."""
    out: dict[str, Values] = defaultdict(dict)
    for row in key_rows:
        config = by_dir.get(row["run_dir"])
        if config is None:
            raise SystemExit(f"nessuna configurazione legge {row['run_dir']}")
        verdict = found[(row["item_id"], row["pair"], row["arm"])]
        value = {"same": 1, "different": 0}.get(verdict)
        if row["item_id"] in out[config] and out[config][row["item_id"]] != value:
            raise SystemExit(f"{config} {row['item_id']}: due verdetti diversi")
        out[config][row["item_id"]] = value
    return out


def rate(config: str, measure: str, values: Values) -> dict[str, Any]:
    decided = [v for v in values.values() if v is not None]
    return {
        "config": config,
        "measure": measure,
        "solutions": len(values),
        "decided": len(decided),
        "yes": sum(decided),
        "share": round(sum(decided) / len(decided), 3) if decided else "",
        "undecided": len(values) - len(decided),
    }


def compare(left: Values, right: Values, mcnemar: Any | None) -> dict[str, Any]:
    both = [(left[i], right[i]) for i in left if left[i] is not None and right.get(i) is not None]
    only_left = sum(a == 1 and b == 0 for a, b in both)
    only_right = sum(a == 0 and b == 1 for a, b in both)
    return {
        "both": len(both),
        "only_left": only_left,
        "only_right": only_right,
        "p": mcnemar(only_left, only_right) if mcnemar else "",
    }


def repeatability(sheets: Path, data: Mapping[str, Mapping[str, Values]]) -> list[dict[str, Any]]:
    """Disaccordi fra configurazioni con soluzioni identiche, sugli item identici."""
    blocks = _script("syllabus_judge").blocks
    solutions = {}
    for c in REPLICAS:
        key = items_of(sheets / c / "didattica" / "chiave_didattica.csv")
        text = (sheets / c / "didattica" / "scheda_didattica.md").read_text(encoding="utf-8")
        solutions[c] = {key[code]: steps for code, steps in blocks(text).items()}
    first = solutions[REPLICAS[0]]
    same = [i for i in first if all(solutions[c].get(i) == first[i] for c in REPLICAS)]
    rows = []
    for m in MEASURES:
        for x, y in ((0, 1), (0, 2), (1, 2)):
            a, b = data[REPLICAS[x]][m], data[REPLICAS[y]][m]
            pairs = [(a[i], b[i]) for i in same if a.get(i) is not None and b.get(i) is not None]
            rows.append(
                {
                    "measure": m,
                    "first": REPLICAS[x],
                    "second": REPLICAS[y],
                    "both": len(pairs),
                    "disagree": sum(u != v for u, v in pairs),
                }
            )
    return rows


def collect(
    sheets: Path, judges: Path, rules: Path, majority: Any, method_module: Any
) -> tuple[dict[str, dict[str, Values]], list[dict[str, Any]]]:
    configs = sorted(p.name for p in sheets.iterdir() if p.name.startswith("rq"))
    by_dir = {run_dir_of(sheets, c): c for c in configs}
    data: dict[str, dict[str, Values]] = {c: {} for c in configs}
    extras = []
    for c in configs:
        sheet_key = items_of(sheets / c / "didattica" / "chiave_didattica.csv")
        align_key = items_of(sheets / c / "allineamento" / "chiave_allineamento.csv")
        data[c]["notation"], applicable, conforming = notation(
            align_key, _read(rules / c / "notazione" / "codifica_notazione.csv")
        )
        data[c]["syllabus"], invocations, without = syllabus(
            sheet_key, _read(judges / c / "programma" / "invocazioni.csv")
        )
        data[c]["didactic"] = didactic(
            sheet_key, _read(judges / c / "didattica" / "codifica_didattica.csv"), majority
        )
        attribution = rules / c / "attribuzione" / "attribuzione.csv"
        attributed = _read(attribution) if attribution.is_file() else []
        extras.append(
            {
                "config": c,
                "matrix_applicable": applicable,
                "matrix_conforming": conforming,
                "invocations": invocations,
                "invocations_without_entry": without,
                "attribution_solutions": len(attributed),
                "attributed": sum(r["attributed"] == "1" for r in attributed),
            }
        )
    for group in sorted(p.name for p in (sheets / "metodo").iterdir()):
        if group == "validazione":
            continue
        found = method_module.verdicts(
            sheets / "metodo" / group, judges / "metodo" / group / "codifica_metodo.csv"
        )
        key_rows = _read(sheets / "metodo" / group / "chiave_metodo.csv")
        for c, values in method(found, key_rows, by_dir).items():
            if "method" in data[c]:
                raise SystemExit(f"{c}: il metodo è giudicato in due gruppi")
            data[c]["method"] = values
    return data, extras


def write_run(
    out_root: Path, tables: Mapping[str, tuple[Sequence[Any], list[str]]], extra: Mapping[str, Any]
) -> Path:
    from linalg_rag.config import canonical_hash
    from linalg_rag.manifest import (
        MANIFEST_SCHEMA_VERSION,
        ResultsWriter,
        RunManifest,
        capture_environment,
        capture_git_state,
    )
    from linalg_rag.safety import assert_not_versioned
    from linalg_rag.seeding import SeedState

    snapshot: dict[str, Any] = {"criterion": "D144", **extra}
    manifest = RunManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        run_id=f"{EXPERIMENT_ID}-{canonical_hash(snapshot)[:12]}",
        created_at=dt.datetime.now(dt.UTC).isoformat(),
        experiment_id=EXPERIMENT_ID,
        research_question="alignment",
        config_hash=canonical_hash(snapshot),
        config_snapshot=snapshot,
        git=capture_git_state(),
        environment=capture_environment(),
        seeds=SeedState(seed=0),
    )
    run_dir = assert_not_versioned(out_root / manifest.run_id, reason="D144 result")
    with ResultsWriter(run_dir, manifest) as writer:
        for name, (rows, columns) in tables.items():
            writer.write_csv(name, list(rows), columns)
        writer.write_json("d144.json", dict(extra))
        written: Path = writer.run_dir
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sheets", type=Path, help="le schede con le chiavi, per configurazione")
    parser.add_argument("judges", type=Path, help="le uscite dei giudici del cluster")
    parser.add_argument("rules", type=Path, help="le uscite di notation_rules e attribution_sample")
    parser.add_argument("--validation", type=Path, required=True, help="la codifica dell'autore")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    mcnemar = _script("paired_tests").mcnemar_exact
    kappa = _script("automatic_coding_result").kappa
    majority = _script("didactic_result").majority
    method_module = _script("method_result")

    data, extras = collect(args.sheets, args.judges, args.rules, majority, method_module)
    rates = [rate(c, m, data[c][m]) for c in data for m in MEASURES if m in data[c]]
    tests = []
    for question, left, right in (*PRIMARY, *DESCRIPTIVE):
        primary = question != "RQ2"
        for m in MEASURES:
            if m in data[left] and m in data[right]:
                row = compare(data[left][m], data[right][m], mcnemar if primary else None)
                tests.append(
                    {"question": question, "measure": m, "left": left, "right": right, **row}
                )

    d142 = method_module.verdicts(
        args.sheets / "metodo" / "d142", args.judges / "metodo" / "d142" / "codifica_metodo.csv"
    )
    judged = method_module.verdicts(
        args.sheets / "metodo" / "validazione",
        args.judges / "metodo" / "validazione" / "codifica_metodo.csv",
    )
    author = method_module.verdicts(args.validation, args.validation / "codifica_metodo.csv")
    extra = {
        "d142_pairs": method_module.paired(d142, mcnemar),
        "d142_shares": method_module.shares(d142),
        "validation": method_module.validation(author, judged, kappa),
        "primary_tests": sum(r["p"] != "" for r in tests),
    }
    repeat = repeatability(args.sheets, data)

    for row in rates:
        print(
            f"{row['config']:<22} {row['measure']:<9} {row['yes']:>3}/{row['decided']:<3} "
            f"= {row['share']}  (senza esito {row['undecided']})"
        )
    for row in tests:
        print(
            f"{row['question']} {row['measure']:<9} {row['left']} vs {row['right']}: "
            f"su {row['both']}, solo sinistra {row['only_left']}, solo destra "
            f"{row['only_right']}, p = {row['p'] if row['p'] == '' else format(row['p'], '.2g')}"
        )
    for row in repeat:
        print(
            f"stesso ingresso {row['measure']:<9} {row['first']} / {row['second']}: "
            f"{row['disagree']} disaccordi su {row['both']}"
        )
    print(f"D142: {extra['d142_pairs']}")
    print(f"validazione: {extra['validation']}")
    if args.out is not None:
        tables = {
            "d144_rates.csv": (rates, RATE_COLUMNS),
            "d144_tests.csv": (tests, TEST_COLUMNS),
            "d144_extras.csv": (extras, EXTRA_COLUMNS),
            "d144_repeatability.csv": (repeat, REPEAT_COLUMNS),
        }
        print(f"scritto {write_run(args.out, tables, extra)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
