#!/usr/bin/env python3
"""Le codifiche automatiche di D129 e D130, ridotte alle tabelle che la tesi cita.

    python scripts/automatic_coding_result.py --auto results/codifica_automatica \\
        --validation codifiche/validazione --out results/automatic_coding_result

**Che cosa produce**, in una run con il suo manifest:

* `agreement.csv` --- l'accordo fra ogni strumento e la codifica alla cieca
  dell'autore sulle dieci soluzioni di validazione (D129), **per criterio**: caselle,
  accordo, kappa di Cohen, e quante volte ciascuno dei due marca il valore raro.
  Il complessivo si scrive per ultimo e marcato come tale: la tesi non lo riporta,
  perché lo gonfiano i criteri che non cambiano quasi mai (D129);
* `syllabus.csv` --- per braccio, le invocazioni che trovano una voce del checklist e
  quelle che non la trovano, e le soluzioni senza esito (D130);
* `unmatched.csv` --- le invocazioni senza voce, per esteso, per l'appendice;
* `attribution.csv` --- per braccio, le soluzioni che rimandano al materiale (D37).

La didattica, la notazione e la fondatezza per braccio le producono
`didactic_result.py` e `alignment_result.py`, dagli stessi file: qui non si
ricalcolano.

**Il valore raro**, per strumento: «non conforme» per la notazione, «supportato»
per la fondatezza, 1 per la griglia didattica. È la colonna che mostra se lo
strumento vede i casi che distinguono, oltre a concordare sugli ovvi.
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

EXPERIMENT_ID = "automatic_coding_result"

#: Strumento, cartella, file, valore raro.
INSTRUMENTS = (
    ("notation", "allineamento", "codifica_notazione.csv", "non_conforme"),
    ("groundedness", "allineamento", "codifica_fondatezza.csv", "supportato"),
    ("didactic", "didattica", "codifica_didattica.csv", "1"),
)
AGREEMENT_COLUMNS = (
    "instrument",
    "criterion",
    "boxes",
    "agree",
    "share",
    "kappa",
    "author_rare",
    "tool_rare",
)


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def arm_of(run_dir: str) -> str:
    """Il braccio di una riga della chiave, come lo leggono gli altri lettori."""
    return Path(run_dir).parent.name


def kappa(author: Sequence[str], tool: Sequence[str]) -> float | None:
    """Il kappa di Cohen; nessuno quando l'accordo atteso è 1 (un solo valore in gioco)."""
    n = len(author)
    observed = sum(a == b for a, b in zip(author, tool, strict=True)) / n
    first, second = collections.Counter(author), collections.Counter(tool)
    expected = sum(first[v] * second[v] for v in set(first) | set(second)) / (n * n)
    return None if expected >= 1 else (observed - expected) / (1 - expected)


def agreement(
    author: Mapping[tuple[str, str, str], str],
    tool: Mapping[tuple[str, str, str], str],
    instrument: str,
    rare: str,
) -> list[dict[str, Any]]:
    """Per criterio, e il complessivo per ultimo; le caselle che lo strumento lascia
    indecise restano fuori, contate nella differenza fra caselle e totale."""
    if set(author) != set(tool):
        raise SystemExit(f"{instrument}: autore e strumento non hanno le stesse caselle")
    grouped: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    for key, value in author.items():
        # «contraddetto» non esiste per lo strumento: per l'accordo vale non sostenuto.
        author_value = "non_supportato" if value == "contraddetto" else value
        if tool[key]:
            grouped[key[2]].append((author_value, tool[key]))
    grouped["overall_not_reported"] = [pair for pairs in grouped.values() for pair in pairs]
    rows = []
    for criterion, pairs in grouped.items():
        mine, theirs = [p[0] for p in pairs], [p[1] for p in pairs]
        agree = sum(a == b for a, b in pairs)
        found = kappa(mine, theirs)
        rows.append(
            {
                "instrument": instrument,
                "criterion": criterion,
                "boxes": len(pairs),
                "agree": agree,
                "share": f"{agree / len(pairs):.3f}",
                "kappa": "" if found is None else f"{found:.3f}",
                "author_rare": mine.count(rare),
                "tool_rare": theirs.count(rare),
            }
        )
    return rows


#: La nota che l'autore scrive su una casella che la regola aveva lasciato indecisa
#: (D129). Nel foglio dello strumento il valore c'è, ma è dell'autore.
AUTHOR_DECIDED = "deciso dall'autore"


def boxes(path: Path, rename: Mapping[str, str] | None = None) -> dict[Any, str]:
    """(codice, unità, criterio) -> valore; con `rename`, i soli codici della validazione.

    Con `rename` si legge il foglio dello strumento, e una casella decisa dall'autore
    vi torna indecisa: contata come decisione dello strumento, l'accordo
    confronterebbe l'autore con se stesso. Così, 2026-10-04, le caselle della
    convenzione `vector_as_row_tuple` erano passate da 8 a 10 rifacendo la run.
    """
    found = {}
    for row in _read(path):
        if rename is not None and row["blind_code"] not in rename:
            continue
        code = rename[row["blind_code"]] if rename is not None else row["blind_code"]
        criterion = row.get("indicator") or row["criterion"]
        by_author = rename is not None and (row.get("note") or "").startswith(AUTHOR_DECIDED)
        found[(code, row["unit"], criterion)] = "" if by_author else row["value"]
    return found


def syllabus(
    invocations: Sequence[Mapping[str, str]], arms: Mapping[str, str]
) -> list[dict[str, Any]]:
    per: dict[str, dict[str, Any]] = {}
    for arm in sorted(set(arms.values())):
        per[arm] = {
            "arm": arm,
            "solutions": 0,
            "solutions_without_outcome": 0,
            "invocations": 0,
            "in_checklist": 0,
            "not_in_checklist": 0,
            "solutions_with_unmatched": 0,
        }
    seen: dict[str, set[str]] = collections.defaultdict(set)
    for row in invocations:
        arm = arms[row["blind_code"]]
        seen[arm].add(row["blind_code"])
        if row["in_checklist"] == "":
            per[arm]["solutions_without_outcome"] += 1
            continue
        per[arm]["invocations"] += 1
        per[arm]["in_checklist" if row["in_checklist"] == "1" else "not_in_checklist"] += 1
    for arm, codes in seen.items():
        per[arm]["solutions"] = len(codes)
        per[arm]["solutions_with_unmatched"] = len(
            {
                r["blind_code"]
                for r in invocations
                if arms[r["blind_code"]] == arm and r["in_checklist"] == "0"
            }
        )
    return list(per.values())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--auto", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument(
        "--codes", type=Path, default=REPO / "codifiche/chiavi/chiave_codici_validazione.csv"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    rename = {r["blind_code"]: r["codice_validazione"] for r in _read(args.codes)}
    agreement_rows: list[dict[str, Any]] = []
    for instrument, folder, name, rare in INSTRUMENTS:
        tool = boxes(args.auto / folder / name, rename)
        author = boxes(args.validation / folder / name)
        agreement_rows += agreement(author, tool, instrument, rare)

    arms = {
        r["blind_code"]: arm_of(r["run_dir"])
        for r in _read(args.auto / "didattica" / "chiave_didattica.csv")
    }
    invocations = _read(args.auto / "programma" / "invocazioni.csv")
    syllabus_rows = syllabus(invocations, arms)
    unmatched = [
        {
            "arm": arms[r["blind_code"]],
            "blind_code": r["blind_code"],
            "step": r["step"],
            "used": r["used"],
        }
        for r in invocations
        if r["in_checklist"] == "0"
    ]
    attribution: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    for row in _read(args.auto / "attribuzione" / "attribuzione.csv"):
        attribution[arms[row["blind_code"]]][0] += 1
        attribution[arms[row["blind_code"]]][1] += int(row["attributed"])
    attribution_rows = [
        {"arm": arm, "solutions": n, "attributed": k} for arm, (n, k) in sorted(attribution.items())
    ]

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

    snapshot = {"criterion": ["D129", "D130", "D37"], "validation_solutions": len(rename)}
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
    run_dir = assert_not_versioned(args.out / manifest.run_id, reason="automatic coding result")
    with ResultsWriter(run_dir, manifest) as writer:
        writer.write_csv("agreement.csv", agreement_rows, AGREEMENT_COLUMNS)
        writer.write_csv("syllabus.csv", syllabus_rows, tuple(syllabus_rows[0]))
        writer.write_csv("unmatched.csv", unmatched, ("arm", "blind_code", "step", "used"))
        writer.write_csv("attribution.csv", attribution_rows, ("arm", "solutions", "attributed"))
        written = writer.run_dir
    print(f"scritto {written}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
