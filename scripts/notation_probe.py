#!/usr/bin/env python3
"""Perché le soluzioni scrivono le matrici fra quadre: una sonda sul prompt di generazione (D146).

    python scripts/notation_probe.py \\
        experiments/rq5_open_vs_commercial/nemotron_no_retrieval.yaml \\
        --out results/notation_probe

**La domanda.** Il capitolo 10 trova che ogni soluzione che scrive una matrice per
esteso la scrive fra quadre, `[[1, 2], [3, 4]]`, mentre i libri usano le tonde.
Il prompt della fase A chiede «la notazione matematica in testo semplice […]; non
usare LaTeX», e su una riga di testo semplice una matrice si scrive di solito come
lista annidata. L'altra spiegazione possibile è la notazione dei claim formali, che
il prompt della fase B scrive fra quadre; ma la fase B viene dopo la fase A.

**Tre bracci, solo la fase A** (`write_steps`: nessun claim, nessuna formalizzazione),
sugli stessi item, con lo stesso modello e la stessa temperatura del config:

* `attuale`: il prompt di ogni run;
* `senza_vincolo`: la frase sulla notazione tolta, tutto il resto identico;
* `tonde`: la frase tenuta, più la richiesta di scrivere le matrici fra tonde.

Il primo braccio da solo separa le due spiegazioni: se le quadre compaiono senza che
la fase B sia mai chiamata, non vengono dai claim. Gli altri due dicono se il
vincolo del testo semplice è la causa e se una frase del prompt basta a correggerla.

**Gli item** sono quelli del set del corso il cui testo scrive una matrice fra tonde
(`\\left(` seguito da `\\begin{array}`): il modello la vede fra tonde e deve
riscriverla. Un campione con un seme dichiarato.

**Il conteggio** usa la regola del capitolo 10 (`notation_rules.matrix_round_delimiters`)
e in più conta le matrici fra tonde scritte in testo semplice, `((1, 2), (3, 4))`,
che quella regola non riconosce perché nelle run il prompt vietava il LaTeX.

Diagnostica, non una run della tesi: nessun verdetto, nessuna soglia. I testi delle
soluzioni derivano dal corpus e vanno solo in una directory ignorata da git.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import random
import re
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import yaml  # noqa: E402

from linalg_rag.config import ComponentConfig  # noqa: E402
from linalg_rag.env_file import load_env_file  # noqa: E402
from linalg_rag.evaluation.gal_evalset import load_gal_items  # noqa: E402
from linalg_rag.evaluation.gal_harness import load_problem_text  # noqa: E402
from linalg_rag.generation.prompted import GenerationError, PromptedSolutionGenerator  # noqa: E402
from linalg_rag.manifest import capture_git_state  # noqa: E402
from linalg_rag.models.registry import build_component  # noqa: E402
from linalg_rag.safety import assert_not_versioned  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
SOLVE_PROMPT = REPO / "prompts/generation/solve.yaml"
SEED = 20261031

#: La frase del prompt che la sonda toglie o estende, byte per byte: se il prompt
#: cambia, la sonda si rifiuta invece di misurare un braccio che non esiste.
NOTATION = (
    "Scrivi in italiano. La notazione matematica in testo semplice\n"
    "  (det(A), rango(A), A^{-1}, A^T); non usare LaTeX."
)
ARMS = {
    "attuale": NOTATION,
    "senza_vincolo": "Scrivi in italiano.",
    "tonde": NOTATION
    + "\n  Scrivi le matrici fra parentesi tonde, riga per riga: ((1, 2), (3, 4)).",
}

_ROUND_IN_PROBLEM = re.compile(r"\\left\s*\(\s*\\begin\{array\}")
#: Una matrice fra tonde in testo semplice: due righe fra tonde dentro una tonda.
_PLAIN_ROUND = re.compile(r"\(\s*\(\s*[^()]+?\)\s*,\s*\(")


def _rules() -> Any:
    path = REPO / "scripts/notation_rules.py"
    spec = importlib.util.spec_from_file_location("notation_rules", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def variant(text: str, arm: str) -> str:
    """Il prompt di generazione con la frase sulla notazione del braccio ``arm``."""
    if text.count(NOTATION) != 1:
        raise ValueError("la frase sulla notazione non compare una volta sola nel prompt")
    return text.replace(NOTATION, ARMS[arm])


def classify(text: str, rules: Any) -> dict[str, Any]:
    """Come una soluzione scrive le matrici: la regola del capitolo 10 e le tonde in chiaro."""
    outcome, _ = rules.matrix_round_delimiters(text)
    return {
        "regola": outcome,
        "tonde_testo": bool(_PLAIN_ROUND.search(text)),
        "latex": "\\begin" in text,
    }


def sample(items: Sequence[Any], content_root: Path, n: int) -> list[Any]:
    with_matrix = [
        item for item in items if _ROUND_IN_PROBLEM.search(load_problem_text(item, content_root))
    ]
    with_matrix.sort(key=lambda item: item.item_id)
    return random.Random(SEED).sample(with_matrix, min(n, len(with_matrix)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="un config RQ5 senza retrieval: backend e agente")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--items", type=int, default=20)
    args = parser.parse_args(argv)

    out = assert_not_versioned(args.out, reason="testi di soluzioni sul corpus")
    out.mkdir(parents=True, exist_ok=True)
    load_env_file()
    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    backend = build_component("llm_backend", ComponentConfig(**raw["llm_backend"]))
    if backend is None:
        print("il config non nomina un llm_backend", file=sys.stderr)
        return 2
    content_root = REPO / raw["paths"]["content_root"]
    items = sample(load_gal_items(REPO / raw["extras"]["gal_items"]), content_root, args.items)
    rules = _rules()
    base = SOLVE_PROMPT.read_text(encoding="utf-8")

    rows: list[dict[str, Any]] = []
    prompts: dict[str, str] = {}
    for arm in ARMS:
        path = out / f"solve_{arm}.yaml"
        path.write_text(variant(base, arm), encoding="utf-8")
        prompts[arm] = hashlib.sha256(path.read_bytes()).hexdigest()
        params = dict(raw["agent"]["params"], solve_prompt_path=path, formalise=False)
        generator = PromptedSolutionGenerator(backend=backend, **params)
        for item in items:
            problem = load_problem_text(item, content_root)
            try:
                steps = generator.write_steps(problem, item_id=item.item_id).steps
                text, error = "\n".join(step.statement for step in steps), ""
            except GenerationError as exc:
                text, error = "", str(exc)[:200]
            row = {"braccio": arm, "item": item.item_id, "errore": error, **classify(text, rules)}
            rows.append({**row, "testo": text})
            print(arm, item.item_id, row["regola"], row["tonde_testo"], error[:60], flush=True)

    with (out / "soluzioni.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        arm: dict(
            Counter(row["regola"] for row in rows if row["braccio"] == arm and not row["errore"]),
            tonde_testo=sum(row["tonde_testo"] for row in rows if row["braccio"] == arm),
            latex=sum(row["latex"] for row in rows if row["braccio"] == arm),
            errori=sum(bool(row["errore"]) for row in rows if row["braccio"] == arm),
        )
        for arm in ARMS
    }
    record = {
        "commit": capture_git_state(REPO).commit,
        "config": args.config,
        "model_id": backend.model_id,
        "seed": SEED,
        "items": [item.item_id for item in items],
        "prompt_sha256": prompts,
        "summary": summary,
    }
    (out / "notation_probe.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
