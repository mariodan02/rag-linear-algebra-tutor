#!/usr/bin/env python3
"""L'attribuzione del retrieval sulle 60 soluzioni del campione di D123 (D37).

    python scripts/attribution_sample.py codifiche/didattica \\
        --out results/codifica_automatica/attribuzione

**Che cosa fa.** Applica la regola versionata di D37
(`eval_sets/attribution/cues_it.yaml`, `provenance: draft`) alla prosa dei passi
di ogni soluzione, letta dalla stessa scheda della griglia didattica, e scrive per
soluzione se almeno un segnale di rimando esplicito al materiale del corso scatta,
e quali. È l'unica delle quattro metriche di allineamento che il capitolo 2
prevedeva automatica fin dall'inizio: nessun modello, nessuna codifica.

**La regola è una bozza**, e si carica solo dichiarandolo (`allow_draft`): ogni
cifra prodotta qui è una cifra sulla regola oltre che sulle soluzioni (D37).
"""

from __future__ import annotations

import argparse
import collections
import csv
import re
import sys
from pathlib import Path

from linalg_rag.evaluation.attribution import detect_attribution, load_attribution_rule

REPO = Path(__file__).resolve().parent.parent
RULE = REPO / "eval_sets" / "attribution" / "cues_it.yaml"

_BLOCK = re.compile(r"^## ([SV]\d+)\s*$", re.MULTILINE)
_STEP = re.compile(r"^(\d+)\.\s+(.*?)(?=^\d+\.\s|\Z)", re.MULTILINE | re.DOTALL)


def prose(sheet: str) -> dict[str, str]:
    """I passi di ogni soluzione, uniti: la prosa su cui la regola si applica."""
    matches = list(_BLOCK.finditer(sheet))
    found: dict[str, str] = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(sheet)
        body = sheet[match.end() : end]
        solution = body.split("**Soluzione**", 1)[1].split("\n*Per ogni passo:*", 1)[0]
        steps = [" ".join(m.group(2).split()) for m in _STEP.finditer(solution.strip())]
        found[match.group(1)] = "\n".join(steps)
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sheet_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rule", type=Path, default=RULE)
    args = parser.parse_args(argv)
    rule = load_attribution_rule(args.rule, allow_draft=True)
    texts = prose((args.sheet_dir / "scheda_didattica.md").read_text(encoding="utf-8"))
    rows = []
    for code in sorted(texts):
        cues = detect_attribution(texts[code], rule)
        rows.append(
            {
                "blind_code": code,
                "attributed": "1" if cues else "0",
                "cues": ";".join(cues),
                "rule_version": rule.version,
            }
        )
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "attribuzione.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    counts = collections.Counter(r["attributed"] for r in rows)
    print(f"{len(rows)} soluzioni: attribuite {counts['1']}, non attribuite {counts['0']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
