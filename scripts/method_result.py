#!/usr/bin/env python3
"""L'aderenza al metodo del libro, letta (D142): quote per braccio, McNemar per coppia, kappa.

    python scripts/method_result.py ~/codifica-metodo/run ~/codifica-metodo/uscite/metodo \\
        --validation ~/codifica-metodo/validazione --judge Qwen/Qwen3.6-35B-A3B \\
        --out results/method_adherence

**Che cosa legge.** La chiave della scheda della run (`chiave_metodo.csv`, scritta da
`scripts/method_sheet.py`), i verdetti del giudice (`codifica_metodo.csv`, scritto
da `scripts/method_judge.py`) e, per la validazione, la scheda che l'autore ha
codificato alla cieca con la sua chiave.

**Che cosa scrive**, per coppia e per braccio:

* la quota di `same` sulle soluzioni confrontabili, con il denominatore accanto e
  i verdetti mancanti contati a parte;
* per coppia, il McNemar esatto sugli item confrontabili in entrambi i bracci:
  `same` solo con retrieval contro `same` solo senza;
* l'accordo e il kappa di Cohen fra autore e giudice su `same` contro non-`same`,
  sulle soluzioni che entrambi hanno deciso;
* l'incrocio con la correttezza, **per strato** e senza verdetto: per braccio, il
  giudizio del validatore sull'intera soluzione contro il verdetto sul metodo; per
  coppia, fra gli item giudicati sound e confrontabili in entrambi i bracci, quanti
  cambiano metodo da un braccio all'altro. Il giudizio del validatore si legge dal
  checkpoint che la chiave nomina (`judge_sound`).

Il verdetto di D142 si legge sulla coppia di Nemotron; questo script stampa le
cifre e non decide nulla.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import importlib.util
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

EXPERIMENT_ID = "method_adherence"
ARMS = ("no_retrieval", "retrieval")
ROW_COLUMNS = (
    "pair",
    "arm",
    "solutions",
    "undecided",
    "comparable",
    "same",
    "same_share",
)
PAIR_COLUMNS = ("pair", "both_comparable", "only_retrieval", "only_no_retrieval", "p")
CROSS_COLUMNS = (
    "pair",
    "stratum",
    "arm",
    "sound_same",
    "sound_different",
    "unsound_same",
    "unsound_different",
    "left_out",
)
SOUND_BOTH_COLUMNS = (
    "pair",
    "stratum",
    "sound_comparable_in_both",
    "method_differs",
    "to_book_with_retrieval",
    "from_book_with_retrieval",
    "left_out",
)

Key = tuple[str, str, str]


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


def verdicts(sheet_dir: Path, coded: Path) -> dict[Key, str]:
    """(item, coppia, braccio) → verdetto, `""` dove manca; la chiave scioglie il codice."""
    key = {row["blind_code"]: row for row in _read(sheet_dir / "chiave_metodo.csv")}
    found: dict[Key, str] = {}
    for row in _read(coded):
        entry, value = key[row["blind_code"]], row["verdict"].strip()
        if value not in ("same", "different", "not_comparable", ""):
            raise SystemExit(f"{coded}: {row['blind_code']} porta il verdetto {value!r}")
        found[(entry["item_id"], entry["pair"], entry["arm"])] = value
    if len(found) != len(key):
        raise SystemExit(f"{coded}: {len(found)} verdetti per {len(key)} soluzioni")
    return found


def shares(found: Mapping[Key, str]) -> list[dict[str, Any]]:
    rows = []
    for pair in sorted({k[1] for k in found}):
        for arm in ARMS:
            values = [v for (_, p, a), v in found.items() if p == pair and a == arm]
            decided = [v for v in values if v]
            comparable = [v for v in decided if v != "not_comparable"]
            same = sum(v == "same" for v in comparable)
            rows.append(
                {
                    "pair": pair,
                    "arm": arm,
                    "solutions": len(values),
                    "undecided": len(values) - len(decided),
                    "comparable": len(comparable),
                    "same": same,
                    "same_share": round(same / len(comparable), 3) if comparable else "",
                }
            )
    return rows


def paired(found: Mapping[Key, str], mcnemar: Any) -> list[dict[str, Any]]:
    """Gli item confrontabili in entrambi i bracci, e le due discordanze."""
    rows = []
    for pair in sorted({k[1] for k in found}):
        items = sorted({i for (i, p, _) in found if p == pair})
        both = [
            (found[(i, pair, "no_retrieval")], found[(i, pair, "retrieval")])
            for i in items
            if all(found[(i, pair, a)] in ("same", "different") for a in ARMS)
        ]
        only_ret = sum(n != "same" and r == "same" for n, r in both)
        only_no = sum(n == "same" and r != "same" for n, r in both)
        rows.append(
            {
                "pair": pair,
                "both_comparable": len(both),
                "only_retrieval": only_ret,
                "only_no_retrieval": only_no,
                "p": round(mcnemar(only_ret, only_no), 4),
            }
        )
    return rows


def validation(author: Mapping[Key, str], judge: Mapping[Key, str], kappa: Any) -> dict[str, Any]:
    """Autore contro giudice su `same` contro non-`same`, dove entrambi hanno deciso."""
    missing = sorted(k for k in author if k not in judge)
    if missing:
        raise SystemExit(f"la run non ha giudicato {len(missing)} soluzioni della validazione")
    pairs = [(a == "same", judge[k] == "same") for k, a in author.items() if a and judge[k]]
    mine = ["same" if a else "other" for a, _ in pairs]
    theirs = ["same" if j else "other" for _, j in pairs]
    agree = sum(a == j for a, j in pairs)
    k = kappa(mine, theirs) if pairs else None
    return {
        "solutions": len(author),
        "both_decided": len(pairs),
        "agreement": round(agree / len(pairs), 3) if pairs else None,
        "kappa": round(k, 3) if k is not None else None,
        "author_same": sum(a for a, _ in pairs),
        "judge_same": sum(j for _, j in pairs),
    }


def soundness(sheet_dir: Path) -> dict[Key, tuple[str, bool | None]]:
    """(item, coppia, braccio) → (strato, giudizio del validatore), dal checkpoint della run.

    Un item scritto due volte vale nella sua ultima riga, come per i report. Un
    giudizio mancante resta `None`: l'item esce dall'incrocio e si conta.
    """
    read: dict[str, dict[str, tuple[str, bool | None]]] = {}
    found: dict[Key, tuple[str, bool | None]] = {}
    for row in _read(sheet_dir / "chiave_metodo.csv"):
        source = row["run_dir"]
        if source not in read:
            path = Path(source)
            if path.suffix != ".jsonl":
                raise SystemExit(f"{source}: l'incrocio legge il checkpoint (.jsonl) della run")
            read[source] = {}
            # split("\n"), non splitlines(): un testo puo' portare U+2028.
            for line in path.read_text(encoding="utf-8").split("\n"):
                if line.strip():
                    result = json.loads(line)["result"]
                    read[source][str(result["item_id"])] = (
                        str(result["stratum"]),
                        result.get("judge_sound"),
                    )
        found[(row["item_id"], row["pair"], row["arm"])] = read[source][row["item_id"]]
    return found


def crossed(
    found: Mapping[Key, str], sound: Mapping[Key, tuple[str, bool | None]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Le due letture descrittive di D142, per coppia e per strato; nessun verdetto."""
    per_arm, per_pair = [], []
    pairs = sorted({k[1] for k in found})
    strata = sorted({stratum for stratum, _ in sound.values()})
    for pair in pairs:
        for stratum in strata:
            keys = [k for k in found if k[1] == pair and sound[k][0] == stratum]
            for arm in ARMS:
                counts = dict.fromkeys(CROSS_COLUMNS[3:], 0)
                for key in (k for k in keys if k[2] == arm):
                    judged, method = sound[key][1], found[key]
                    if judged is None or method not in ("same", "different"):
                        counts["left_out"] += 1
                    else:
                        counts[f"{'sound' if judged else 'unsound'}_{method}"] += 1
                per_arm.append({"pair": pair, "stratum": stratum, "arm": arm, **counts})
            items = sorted({k[0] for k in keys})
            both = [
                i
                for i in items
                if all(
                    sound[(i, pair, a)][1] is True and found[(i, pair, a)] in ("same", "different")
                    for a in ARMS
                )
            ]
            # Which way the method moves with retrieval, where it moves: towards the
            # book's (`same` only with retrieval) or away from it.
            to_book = sum(
                found[(i, pair, "retrieval")] == "same"
                and found[(i, pair, "no_retrieval")] != "same"
                for i in both
            )
            from_book = sum(
                found[(i, pair, "no_retrieval")] == "same"
                and found[(i, pair, "retrieval")] != "same"
                for i in both
            )
            per_pair.append(
                {
                    "pair": pair,
                    "stratum": stratum,
                    "sound_comparable_in_both": len(both),
                    "method_differs": to_book + from_book,
                    "to_book_with_retrieval": to_book,
                    "from_book_with_retrieval": from_book,
                    "left_out": len(items) - len(both),
                }
            )
    return per_arm, per_pair


def write_run(
    out_root: Path,
    rows: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    cross: tuple[Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]]],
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

    snapshot: dict[str, Any] = {"criterion": "D142", **extra}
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
    run_dir = assert_not_versioned(out_root / manifest.run_id, reason="method adherence result")
    with ResultsWriter(run_dir, manifest) as writer:
        writer.write_csv("method_adherence.csv", list(rows), ROW_COLUMNS)
        writer.write_csv("method_adherence_pairs.csv", list(pairs), PAIR_COLUMNS)
        writer.write_csv("method_adherence_cross.csv", list(cross[0]), CROSS_COLUMNS)
        writer.write_csv("method_adherence_sound_both.csv", list(cross[1]), SOUND_BOTH_COLUMNS)
        writer.write_json("method_adherence.json", dict(extra))
        written: Path = writer.run_dir
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sheet_dir", type=Path, help="the run's sheet, with its key")
    parser.add_argument("judged_dir", type=Path, help="method_judge.py's --out")
    parser.add_argument("--validation", type=Path, required=True, help="the author's coded sheet")
    parser.add_argument("--judge", required=True, help="the judge model, as served")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    mcnemar = _script("paired_tests").mcnemar_exact
    kappa = _script("automatic_coding_result").kappa
    judge = verdicts(args.sheet_dir, args.judged_dir / "codifica_metodo.csv")
    author = verdicts(args.validation, args.validation / "codifica_metodo.csv")
    rows, pairs = shares(judge), paired(judge, mcnemar)
    cross = crossed(judge, soundness(args.sheet_dir))
    extra = {"judge": args.judge, "validation": validation(author, judge, kappa)}
    for row in rows:
        print(
            f"{row['pair']:<10} {row['arm']:<13} same {row['same']}/{row['comparable']} "
            f"= {row['same_share']}  (senza verdetto {row['undecided']})"
        )
    for row in pairs:
        print(
            f"{row['pair']:<10} McNemar su {row['both_comparable']}: solo con retrieval "
            f"{row['only_retrieval']}, solo senza {row['only_no_retrieval']}, p = {row['p']}"
        )
    print(f"validazione: {extra['validation']}")
    for row in cross[1]:
        print(
            f"{row['pair']:<10} {row['stratum']:<22} sound e confrontabili in entrambi "
            f"{row['sound_comparable_in_both']}, metodo diverso {row['method_differs']}"
        )
    if args.out is not None:
        print(f"scritto {write_run(args.out, rows, pairs, cross, extra)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
