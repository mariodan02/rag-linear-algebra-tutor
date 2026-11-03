#!/usr/bin/env python3
"""I due fogli dell'allineamento compilati, sciolti con la chiave e ridotti a due tabelle (D124).

    python scripts/alignment_result.py ~/codifica-allineamento --out results/alignment_result
    python scripts/alignment_result.py ~/codifica-allineamento --recode ~/ricodifica \\
        --out results/alignment_result

**Che cosa legge.** La cartella scritta da `scripts/alignment_sheet.py` dopo la
codifica: `codifica_notazione.csv`, `codifica_fondatezza.csv` e
`chiave_allineamento.csv`, che dice di quale item e di quale braccio è ogni
codice cieco. Con `--recode`, una seconda cartella con la ricodifica a distanza,
per l'accordo *interno* al codificatore (protocollo, §5).

**Che cosa rifiuta, prima di contare.** Una casella vuota, un valore fuori
vocabolario, un codice che la chiave non conosce --- lo stesso rifiuto di
`didactic_result.py`, per la stessa ragione: un tasso calcolato su una codifica
non finita sembra un risultato. Un foglio assente invece non è un errore: la
fondatezza si codifica solo dove c'era materiale recuperato, e chi codifica può
consegnare le due metà in momenti diversi.

**Che cosa produce.** Due file, mai sommati fra loro:

* `notation.csv`, per braccio e convenzione: `conforme`, `non conforme`,
  `non applicabile`, e il tasso **sulle sole applicabili**. Una convenzione che
  nessuna soluzione ha occasione di usare non ha tasso, e la riga lo dice con un
  denominatore a zero invece che con uno zero che sembra una violazione;
* `groundedness.csv`, per braccio: la quota di **passi** sostenuti dai brani
  recuperati, con accanto contraddetti e non sostenuti, e quante soluzioni
  contengono almeno un passo contraddetto --- che è la riga che interessa a chi
  legge la tesi, perché un passo contraddetto è il sistema che dice il contrario
  del libro.

Ogni quota esce con il suo denominatore. Il risultato è una run con manifest
sotto `results/`, da cui `make_tables.py` genera le due tabelle.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from linalg_rag.evaluation.notation import load_notation_rubric  # noqa: E402

EXPERIMENT_ID = "alignment_result"
DEFAULT_RUBRIC = REPO / "eval_sets" / "notation" / "rubric.yaml"

#: I due vocabolari, dichiarati qui e non dedotti dal foglio: un valore nuovo che
#: comparisse in una colonna diventerebbe altrimenti una categoria silenziosa.
NOTATION_VALUES = ("conforme", "non_conforme", "non_applicabile")
GROUNDEDNESS_VALUES = ("supportato", "contraddetto", "non_supportato")

NOTATION_COLUMNS = (
    "arm",
    "family",
    "convention",
    "solutions",
    "applicable",
    "conforming",
    "non_conforming",
    "not_applicable",
    "conformity_share",
)
GROUNDEDNESS_COLUMNS = (
    "arm",
    "solutions",
    "steps",
    "supported",
    "contradicted",
    "unsupported",
    "support_share",
    "solutions_with_a_contradiction",
)


class Mark(NamedTuple):
    """Una casella: quale soluzione, quale unità, quale criterio, quale valore."""

    code: str
    unit: str
    criterion: str
    value: str


def _read(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise SystemExit(f"{path} does not exist")
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_marks(path: Path, allowed: Sequence[str]) -> list[Mark]:
    """Le caselle di un foglio, rifiutando il foglio se una è vuota o fuori vocabolario."""
    marks: list[Mark] = []
    empty: list[str] = []
    bad: list[str] = []
    for row in _read(path):
        where = f"{row['blind_code']} {row['unit']} {row['criterion']}"
        value = (row.get("value") or "").strip()
        if value == "":
            empty.append(where)
        elif value not in allowed:
            bad.append(f"{where}: {value!r}")
        else:
            marks.append(Mark(row["blind_code"], row["unit"], row["criterion"], value))
    if empty or bad:
        problems = []
        if empty:
            problems.append(f"{len(empty)} caselle vuote, la prima: {empty[0]}")
        if bad:
            problems.append(f"{len(bad)} valori fuori da {', '.join(allowed)}, il primo: {bad[0]}")
        raise SystemExit(
            f"{path}: la codifica non è finita, e un tasso su una codifica non finita "
            "sembrerebbe un risultato: " + "; ".join(problems)
        )
    return marks


def arm_of(run_dir: str) -> str:
    """Il braccio che una riga della chiave nomina, come lo legge `didactic_result.py`."""
    return Path(run_dir).parent.name


def read_key(sheet_dir: Path) -> dict[str, dict[str, str]]:
    return {row["blind_code"]: row for row in _read(sheet_dir / "chiave_allineamento.csv")}


def _check_codes(marks: Sequence[Mark], key: Mapping[str, Mapping[str, str]]) -> None:
    unknown = sorted({mark.code for mark in marks} - set(key))
    if unknown:
        raise SystemExit(f"codici che la chiave non conosce: {unknown[:5]}")


def notation_rows(
    marks: Sequence[Mark],
    key: Mapping[str, Mapping[str, str]],
    conventions: Sequence[tuple[str, str]],
) -> list[dict[str, Any]]:
    """Una riga per braccio e convenzione, con il tasso sulle sole applicabili.

    Le convenzioni arrivano come coppie (famiglia, id) dalla rubrica, e la famiglia
    viaggia nella riga: il capitolo riporta le tre famiglie a parte, e una tabella
    che le avesse perse le farebbe ricostruire a mano da chi scrive la prosa.

    `non applicabile` non è una violazione: la maggior parte delle soluzioni non ha
    occasione di scrivere un nucleo o un complemento ortogonale, e metterlo al
    denominatore farebbe scendere la conformità al crescere degli argomenti che una
    soluzione non tocca.
    """
    _check_codes(marks, key)
    counted: dict[tuple[str, str, str], int] = defaultdict(int)
    coded: dict[str, set[str]] = defaultdict(set)
    for mark in marks:
        arm = arm_of(key[mark.code]["run_dir"])
        counted[(arm, mark.criterion, mark.value)] += 1
        coded[arm].add(mark.code)
    rows = []
    for arm in sorted(coded):
        for family, convention in conventions:
            conforming = counted[(arm, convention, "conforme")]
            non_conforming = counted[(arm, convention, "non_conforme")]
            not_applicable = counted[(arm, convention, "non_applicabile")]
            applicable = conforming + non_conforming
            rows.append(
                {
                    "arm": arm,
                    "family": family,
                    "convention": convention,
                    "solutions": applicable + not_applicable,
                    "applicable": applicable,
                    "conforming": conforming,
                    "non_conforming": non_conforming,
                    "not_applicable": not_applicable,
                    "conformity_share": conforming / applicable if applicable else None,
                }
            )
    return rows


def groundedness_rows(
    marks: Sequence[Mark], key: Mapping[str, Mapping[str, str]]
) -> list[dict[str, Any]]:
    """Una riga per braccio: i passi, e le soluzioni con almeno un passo contraddetto.

    Le due cifre rispondono a due domande diverse e nessuna sostituisce l'altra: la
    quota di passi dice quanto della soluzione poggia sul materiale, il conto delle
    soluzioni dice in quante il sistema ha detto il contrario del libro almeno una
    volta --- e una soluzione lunga può diluire una contraddizione fino a farla
    sparire dalla prima.
    """
    _check_codes(marks, key)
    counted: dict[tuple[str, str], int] = defaultdict(int)
    coded: dict[str, set[str]] = defaultdict(set)
    contradicted: dict[str, set[str]] = defaultdict(set)
    for mark in marks:
        arm = arm_of(key[mark.code]["run_dir"])
        counted[(arm, mark.value)] += 1
        coded[arm].add(mark.code)
        if mark.value == "contraddetto":
            contradicted[arm].add(mark.code)
    rows = []
    for arm in sorted(coded):
        supported = counted[(arm, "supportato")]
        steps = sum(counted[(arm, value)] for value in GROUNDEDNESS_VALUES)
        rows.append(
            {
                "arm": arm,
                "solutions": len(coded[arm]),
                "steps": steps,
                "supported": supported,
                "contradicted": counted[(arm, "contraddetto")],
                "unsupported": counted[(arm, "non_supportato")],
                "support_share": supported / steps if steps else None,
                "solutions_with_a_contradiction": len(contradicted[arm]),
            }
        )
    return rows


def agreement(first: Sequence[Mark], second: Sequence[Mark]) -> dict[str, dict[str, Any]]:
    """Accordo grezzo per criterio sulle caselle codificate due volte.

    Niente kappa: su poche decine di soluzioni il suo intervallo è più largo di lui,
    e quello che si legge sono le caselle discordi (la scelta di `rq3_audit_result.py`).
    """
    before = {(m.code, m.unit, m.criterion): m.value for m in first}
    per: dict[str, list[bool]] = defaultdict(list)
    for mark in second:
        earlier = before.get((mark.code, mark.unit, mark.criterion))
        if earlier is not None:
            per[mark.criterion].append(earlier == mark.value)
    return {
        criterion: {"boxes": len(same), "agree": sum(same), "share": sum(same) / len(same)}
        for criterion, same in sorted(per.items())
    }


def write_run(
    out_root: Path,
    notation: Sequence[Mapping[str, Any]],
    grounded: Sequence[Mapping[str, Any]],
    extra: Mapping[str, Any],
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

    snapshot: dict[str, Any] = {"criterion": "D124", **extra}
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
    run_dir = assert_not_versioned(out_root / manifest.run_id, reason="alignment result")
    with ResultsWriter(run_dir, manifest) as writer:
        if notation:
            writer.write_csv("notation.csv", list(notation), NOTATION_COLUMNS)
        if grounded:
            writer.write_csv("groundedness.csv", list(grounded), GROUNDEDNESS_COLUMNS)
        writer.write_json("alignment.json", dict(extra))
        written: Path = writer.run_dir
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sheet_dir", type=Path)
    parser.add_argument("--recode", type=Path, default=None, help="la ricodifica a distanza")
    parser.add_argument("--rubric", type=Path, default=DEFAULT_RUBRIC)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    rubric = load_notation_rubric(args.rubric)
    key = read_key(args.sheet_dir)
    conventions = [(c.family.value, c.id) for c in rubric.conventions]

    notation_marks: list[Mark] = []
    grounded_marks: list[Mark] = []
    notation_file = args.sheet_dir / "codifica_notazione.csv"
    grounded_file = args.sheet_dir / "codifica_fondatezza.csv"
    if notation_file.is_file():
        notation_marks = read_marks(notation_file, NOTATION_VALUES)
    if grounded_file.is_file():
        grounded_marks = read_marks(grounded_file, GROUNDEDNESS_VALUES)
    if not notation_marks and not grounded_marks:
        raise SystemExit(f"{args.sheet_dir} non contiene nessuno dei due fogli compilati")

    notation = notation_rows(notation_marks, key, conventions) if notation_marks else []
    grounded = groundedness_rows(grounded_marks, key) if grounded_marks else []
    extra: dict[str, Any] = {
        "rubric_version": rubric.version,
        "rubric_provenance": rubric.provenance.value,
        "groundedness_unit": "step",
        "solutions_coded_notation": len({m.code for m in notation_marks}),
        "solutions_coded_groundedness": len({m.code for m in grounded_marks}),
    }
    if args.recode is not None:
        recoded: dict[str, dict[str, Any]] = {}
        for name, marks, allowed in (
            ("notation", notation_marks, NOTATION_VALUES),
            ("groundedness", grounded_marks, GROUNDEDNESS_VALUES),
        ):
            path = (
                args.recode / f"codifica_{'notazione' if name == 'notation' else 'fondatezza'}.csv"
            )
            if path.is_file() and marks:
                recoded[name] = agreement(marks, read_marks(path, allowed))
        extra["within_coder_agreement"] = recoded

    print(
        "la rubrica notazionale è ricavata dai libri del corso, non dagli appunti: "
        "ogni cifra qui è una cifra su quella rubrica (D50)"
    )
    for row in notation:
        share = f"{row['conformity_share']:.2f}" if row["conformity_share"] is not None else "---"
        print(
            f"{row['arm']:<32} {row['convention']:<24} "
            f"conformi {row['conforming']}/{row['applicable']} ({share}), "
            f"non applicabile {row['not_applicable']}"
        )
    for row in grounded:
        share = f"{row['support_share']:.2f}" if row["support_share"] is not None else "---"
        print(
            f"{row['arm']:<32} fondatezza              "
            f"sostenuti {row['supported']}/{row['steps']} ({share}), "
            f"contraddetti {row['contradicted']} in "
            f"{row['solutions_with_a_contradiction']} soluzioni"
        )
    if args.out is not None:
        print(f"scritto {write_run(args.out, notation, grounded, extra)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
