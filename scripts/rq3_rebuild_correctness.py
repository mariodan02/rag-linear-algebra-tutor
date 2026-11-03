#!/usr/bin/env python3
"""La tabella di correttezza di una corsa gia' finita, ricostruita dal suo CSV.

    python scripts/rq3_rebuild_correctness.py results/rq3_ugmath_final/<run_id>

**Perche' esiste** (D86). La corsa UGMathBench definitiva ha girato per intero ---
496 item, 6 ore di A100 --- e ha scritto `report: null`: la stratificazione e'
chiavata per variante e il join la cercava per item, quindi nessun item aveva uno
strato e D35 ha rifiutato, correttamente, di riportare una partizione a meta'.
Il difetto era nel join e non nei dati: i verdetti sono tutti li', in
`results_ugmath.csv`.

Rifare la corsa per rifare una join sarebbe **sei ore di GPU per un dizionario**,
e per giunta su un cluster condiviso. Questo script rilegge i risultati che la
corsa ha scritto e riesegue **solo** l'ultimo passo, con lo stesso codice che
la corsa avrebbe usato (`ugmath_correctness_records`, `aggregate_correctness`).

**Cosa NON fa, ed e' la ragione per cui puo' esistere.** Non ricalcola nessun
verdetto: non chiama il modello, non chiama il CAS, non tocca il checkpoint.
Se lo facesse sarebbe una corsa nuova con l'identita' di quella vecchia, che e'
esattamente cio' che `verify_manifest.py` esiste per prendere. Riscrive due file
--- `correctness_ugmath.json` e `.csv` --- e lascia intatto tutto il resto,
manifesto compreso: la corsa resta quella, con la sua identita' e il suo hash.

**Rifiuta una corsa incompleta.** `summary_ugmath.json` porta `scope.complete`,
e una tabella costruita su una corsa interrotta avrebbe un denominatore che non
e' quello che dichiara.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from linalg_rag.evaluation.aggregation import aggregate_correctness  # noqa: E402
from linalg_rag.evaluation.benchmarks import UGMathResult, ugmath_correctness_records  # noqa: E402
from linalg_rag.evaluation.strata import load_stratification  # noqa: E402

csv.field_size_limit(10**7)

STRATA = "eval_sets/ugmath/strata.yaml"


def _tristate(raw: str) -> bool | None:
    """`True` / `False` / vuoto, che nel CSV e' il terzo valore (D9)."""
    if raw == "":
        return None
    return raw == "True"


def read_results(path: Path) -> list[UGMathResult]:
    """I risultati per item, riletti nel modello che li ha scritti.

    Passa dal modello e non da un dizionario ad hoc perche' e' il modello a
    portare gli invarianti --- `n_variants >= 0`, il tri-stato di
    `effective_accuracy` --- e una riga che non li rispetta e' una riga che
    questa tabella non deve riportare.
    """
    with path.open(encoding="utf-8", newline="") as handle:
        return [
            UGMathResult(
                item_id=row["item_id"],
                topic=row["topic"],
                level=row["level"],
                n_variants=int(row["n_variants"]),
                variant_outcomes=row["variant_outcomes"],
                n_verified=int(row["n_verified"]),
                n_refuted=int(row["n_refuted"]),
                n_undecided=int(row["n_undecided"]),
                effective_accuracy=_tristate(row["effective_accuracy"]),
                consistent=_tristate(row["consistent"]),
                generator_model=row["generator_model"] or None,
                verifier_impl=row["verifier_impl"] or None,
                total_latency_ms=float(row["total_latency_ms"] or 0.0) or None,
                error=row["error"] or None,
            )
            for row in csv.DictReader(handle)
        ]


def require_complete(run_dir: Path) -> None:
    summary = json.loads((run_dir / "summary_ugmath.json").read_text(encoding="utf-8"))
    scope = summary.get("scope", {})
    if not scope.get("complete"):
        raise SystemExit(
            f"{run_dir}: la corsa dichiara scope.complete={scope.get('complete')!r}. "
            "Una tabella su una corsa interrotta avrebbe un denominatore che non e' "
            "quello che dichiara."
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--strata", default=STRATA)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="stampa la tabella senza scrivere niente nella directory di corsa",
    )
    args = parser.parse_args(argv)

    require_complete(args.run_dir)
    results = read_results(args.run_dir / "results_ugmath.csv")
    records = ugmath_correctness_records(results, strata=load_stratification(args.strata))
    report = aggregate_correctness(records)
    rows = report.as_rows()

    for row in rows:
        print(row)

    if args.dry_run:
        print("\n--dry-run: niente scritto.")
        return 0

    (args.run_dir / "correctness_ugmath.json").write_text(
        json.dumps(
            {
                "benchmark": "ugmath",
                "source": "data/raw/ugmath_linear_algebra_test.csv",
                "strata_file": args.strata,
                "report": rows,
                "rebuilt_by": "scripts/rq3_rebuild_correctness.py",
                "rebuilt_note": (
                    "join ricostruita da results_ugmath.csv: nessun verdetto ricalcolato, "
                    "nessuna chiamata al modello o al CAS (D86)"
                ),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    fields = tuple(records[0].model_fields) if records else ()
    with (args.run_dir / "correctness_ugmath.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        for record in records:
            writer.writerow({f: getattr(record, f) for f in fields})
    print(f"\nscritti correctness_ugmath.json e .csv in {args.run_dir}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
