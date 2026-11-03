#!/usr/bin/env python3
"""Una pagina sola per le tre codifiche a mano, da aprire nel browser.

    python scripts/coding_page.py --didactic ~/codifica-didattica \\
        --alignment ~/codifica-allineamento --out ~/codifica.html

**Perché esiste.** Le tre codifiche --- griglia didattica (D123), conformità
notazionale e fondatezza (D124) --- chiedono qualche migliaio di caselle sulle
*stesse* sessanta soluzioni. Compilare tre CSV a mano, tenendo il posto in tre
file diversi mentre si legge un quarto, è il modo di sbagliare riga: una casella
spostata di una riga sposta un giudizio da una soluzione all'altra e nessun
controllo se ne accorge, perché il file resta ben formato.

La pagina mostra **una soluzione alla volta** con accanto le sue caselle, e
riscrive i tre CSV esattamente com'erano, colonne comprese. Chi codifica legge la
soluzione una volta e la giudica su tutte le griglie, che è anche la ragione per
cui i tre fogli stanno sullo stesso campione (D124).

**Resta cieca.** La pagina si costruisce dai fogli, mai dalle chiavi: non contiene
il braccio che ha scritto una soluzione, né l'item del libro, né un verdetto del
CAS o del giudice. Un `assert` lo verifica prima di scrivere, perché è la
proprietà che rende valida tutta la codifica e una riga di codice distratta
basterebbe a perderla.

**Il lavoro sta nel browser, i risultati in un file.** Le caselle si salvano man
mano in `localStorage`, quindi chiudere la pagina non perde niente; il pulsante
scarica i tre CSV, che si rimettono nelle cartelle di partenza e li leggono
`didactic_result.py` e `alignment_result.py` senza altro passaggio. Niente rete:
è un file locale, e il materiale del corso non esce dalla macchina.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from linalg_rag.evaluation.didactic import load_didactic_rubric  # noqa: E402
from linalg_rag.evaluation.notation import load_notation_rubric  # noqa: E402

DEFAULT_DIDACTIC_RUBRIC = REPO / "eval_sets" / "didactic" / "rubric.yaml"
DEFAULT_NOTATION_RUBRIC = REPO / "eval_sets" / "notation" / "rubric.yaml"

#: I tre fogli, con le colonne che ciascuno deve riavere identiche.
SHEETS = {
    "didattica": ("codifica_didattica.csv", ("blind_code", "unit", "indicator", "value", "note")),
    "notazione": ("codifica_notazione.csv", ("blind_code", "unit", "criterion", "value", "note")),
    "fondatezza": ("codifica_fondatezza.csv", ("blind_code", "unit", "criterion", "value", "note")),
}
NOTATION_VALUES = ("conforme", "non_conforme", "non_applicabile")
GROUNDEDNESS_VALUES = ("supportato", "contraddetto", "non_supportato")

#: Quello che in questa pagina non deve comparire mai. I nomi dei bracci e i
#: verdetti stanno nelle chiavi e nei risultati; la pagina non li legge, e questo
#: elenco è il controllo che non ci siano arrivati per un'altra strada.
FORBIDDEN = (
    "rq2_fixed_pipeline_control",
    "rq2_agentic_verify_regenerate",
    "rq2_agentic_agent_verifies",
    "run_dir",
    "VERIFIED",
    "REFUTED",
    "ABSTAINED",
)

# `S` for the sample of D123/D124, `V` for its relabelled validation copy (D129).
_BLOCK = re.compile(r"^## ([SV]\d+)\s*$", re.MULTILINE)


def read_blocks(path: Path) -> dict[str, str]:
    """Il testo di ogni soluzione, dal foglio generato: `## S001` fino al prossimo."""
    if not path.is_file():
        return {}
    text = path.read_text(encoding="utf-8")
    found: dict[str, str] = {}
    matches = list(_BLOCK.finditer(text))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        found[match.group(1)] = text[match.end() : end].strip()
    return found


def read_sheet(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def boxes(
    rows: Sequence[Mapping[str, str]], criterion_column: str
) -> dict[str, list[dict[str, str]]]:
    """Le caselle per soluzione, nell'ordine del foglio --- che è l'ordine dei passi."""
    per_code: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        per_code[row["blind_code"]].append(
            {
                "unit": row["unit"],
                "criterion": row[criterion_column],
                "value": (row.get("value") or "").strip(),
                "note": row.get("note") or "",
            }
        )
    return dict(per_code)


def solution_text(blocks: Mapping[str, str], code: str) -> str:
    """Il blocco di una soluzione senza la coda promemoria che il foglio stampa."""
    # `\\label` dentro una formula KaTeX non lo legge: è apparato, non contenuto.
    text = re.sub(r"\\label\{[^{}]*\}", "", blocks.get(code, ""))
    return re.split(
        r"^\*Notazione:\*|^\*Fondatezza:\*|^\*Indicatori", text, maxsplit=1, flags=re.M
    )[0].strip()


def payload(
    didactic_dir: Path, alignment_dir: Path, didactic_rubric: Any, notation_rubric: Any
) -> dict[str, Any]:
    """Tutto quello che la pagina mostra, e niente altro."""
    didactic_rows = read_sheet(didactic_dir / SHEETS["didattica"][0])
    notation_rows = read_sheet(alignment_dir / SHEETS["notazione"][0])
    grounded_rows = read_sheet(alignment_dir / SHEETS["fondatezza"][0])
    if not didactic_rows and not notation_rows and not grounded_rows:
        raise SystemExit("nessuno dei tre fogli esiste: genera prima le schede")

    # Il testo lungo viene dal foglio dell'allineamento, che porta anche i brani
    # recuperati; quello didattico resta la riserva per una soluzione che lì manca.
    blocks = read_blocks(didactic_dir / "scheda_didattica.md")
    blocks |= read_blocks(alignment_dir / "scheda_allineamento.md")

    codes: list[str] = []
    for rows in (didactic_rows, notation_rows, grounded_rows):
        for row in rows:
            if row["blind_code"] not in codes:
                codes.append(row["blind_code"])
    codes.sort(key=lambda code: int(code[1:]))

    didactic_boxes = boxes(didactic_rows, "indicator")
    notation_boxes = boxes(notation_rows, "criterion")
    grounded_boxes = boxes(grounded_rows, "criterion")
    return {
        "solutions": [
            {
                "code": code,
                "text": solution_text(blocks, code),
                "didattica": didactic_boxes.get(code, []),
                "notazione": notation_boxes.get(code, []),
                "fondatezza": grounded_boxes.get(code, []),
            }
            for code in codes
        ],
        "indicators": {
            indicator.id: {
                "family": indicator.family.value,
                "scope": indicator.scope.value,
                "definition": indicator.definition,
                "guidance": indicator.coder_guidance,
            }
            for indicator in didactic_rubric.indicators
        },
        "conventions": {
            convention.id: {
                "family": convention.family.value,
                "convention": convention.convention,
                "guidance": convention.coder_guidance,
            }
            for convention in notation_rubric.conventions
        },
        "notation_values": list(NOTATION_VALUES),
        "groundedness_values": list(GROUNDEDNESS_VALUES),
        "sheets": {
            name: {"file": file, "columns": list(columns)}
            for name, (file, columns) in SHEETS.items()
        },
        "rubrics": {
            "didactic": didactic_rubric.version,
            "notation": notation_rubric.version,
            "draft": bool(didactic_rubric.is_draft),
        },
    }


def check_blind(data: Mapping[str, Any]) -> None:
    """Nessun braccio, nessun item, nessun verdetto: il controllo che vale la codifica."""
    text = json.dumps(data, ensure_ascii=False)
    found = [word for word in FORBIDDEN if word in text]
    if found:
        raise SystemExit(f"la pagina non è cieca, contiene {found}: non si scrive")


#: KaTeX, se qualcuno l'ha messo accanto alla pagina. Si collega per percorso
#: relativo e **mai da una CDN**: la pagina deve funzionare senza rete, e chiedere
#: un file a un server mentre si legge il materiale del corso manderebbe fuori,
#: nel log di quel server, quando e quanto si sta codificando.
KATEX_HEAD = """<link rel="stylesheet" href="katex/katex.min.css">
<script defer src="katex/katex.min.js"></script>
<script defer src="katex/auto-render.min.js"></script>"""


def katex_head(out: Path) -> str:
    """I tag di KaTeX se la cartella c'è accanto al file, altrimenti niente.

    Senza, la pagina resta usabile e mostra le formule in sorgente. È il caso che
    la rende utilizzabile ovunque: il file si copia da solo, la cartella no.
    """
    return KATEX_HEAD if (out.parent / "katex" / "katex.min.js").is_file() else ""


def render(data: Mapping[str, Any], out: Path) -> str:
    """La pagina: un file solo, nessuna rete, il lavoro salvato nel browser."""
    template = (Path(__file__).resolve().parent / "coding_page.html").read_text(encoding="utf-8")
    return template.replace("__KATEX_HEAD__", katex_head(out)).replace(
        "__DATA__", json.dumps(data, ensure_ascii=False)
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--didactic", type=Path, required=True, help="la cartella della griglia")
    parser.add_argument(
        "--alignment", type=Path, required=True, help="la cartella dell'allineamento"
    )
    parser.add_argument("--out", type=Path, required=True, help="il file .html da aprire")
    parser.add_argument("--didactic-rubric", type=Path, default=DEFAULT_DIDACTIC_RUBRIC)
    parser.add_argument("--notation-rubric", type=Path, default=DEFAULT_NOTATION_RUBRIC)
    args = parser.parse_args(argv)

    from linalg_rag.safety import assert_not_versioned

    data = payload(
        args.didactic,
        args.alignment,
        load_didactic_rubric(args.didactic_rubric, allow_draft=True),
        load_notation_rubric(args.notation_rubric),
    )
    check_blind(data)
    out = assert_not_versioned(args.out, reason="coding page")
    out.write_text(render(data, out), encoding="utf-8")
    counts = {
        name: sum(len(solution[name]) for solution in data["solutions"])
        for name in ("didattica", "notazione", "fondatezza")
    }
    total = sum(counts.values())
    print(
        f"{len(data['solutions'])} soluzioni, {total} caselle: "
        + ", ".join(f"{name} {number}" for name, number in counts.items())
    )
    print(f"scritto {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
