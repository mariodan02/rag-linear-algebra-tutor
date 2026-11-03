#!/usr/bin/env python3
"""La fondatezza di ogni passo, con la *faithfulness* di RAGAS e Nemotron come modello (D129).

    python scripts/groundedness_ragas.py codifiche/allineamento \\
        --base-url http://127.0.0.1:8000/v1 --model nvidia/nemotron-3-super-120b-a12b \\
        --out results/codifica_automatica/allineamento

**Che cosa misura.** Per ogni passo di una soluzione: RAGAS scompone il passo in
enunciati atomici, poi chiede al modello se ciascuno è sostenuto dai brani del
libro che il sistema aveva davanti --- gli stessi che la scheda di D124 mostra.
Il punteggio è la quota di enunciati sostenuti. Come D129 fissa prima di vederne
uno: il passo è **supportato** se la quota è 1, **non supportato** altrimenti.
RAGAS non distingue il contraddetto, quindi questo valore non compare mai. Un
passo da cui RAGAS non ricava nessun enunciato resta **indeciso** (casella vuota,
con la ragione), fuori da ogni tasso.

**Stessi ingressi della codifica umana.** Il problema, il passo, i brani: letti
dalla scheda che l'autore ha codificato, non ricostruiti altrove, così la
differenza fra i due giudizi è la differenza fra chi giudica e non fra cosa
guardava. Il testo del passo si confronta riga per riga con il foglio vuoto: se
la scheda e il foglio non hanno gli stessi passi, lo script si ferma.

**Autonomo.** Gira nell'ambiente di RAGAS (`envs/ragas` sul cluster), che non ha
il pacchetto del repository: dipende solo da `ragas` e da `openai`. Il modello è
servito da vLLM sul nodo, temperatura 0, risposte in JSON (il modo che RAGAS usa
per un client OpenAI). Un checkpoint per passo permette di riprendere.

Sul terminale solo conteggi: gli esiti non devono arrivare a chi deve ancora
codificare alla cieca.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

SUPPORTATO, NON_SUPPORTATO, INDECISO = "supportato", "non_supportato", ""

_BLOCK = re.compile(r"^## ([SV]\d+)\s*$", re.MULTILINE)
_STEP = re.compile(r"^(\d+)\.\s+(.*?)(?=^\d+\.\s|\Z)", re.MULTILINE | re.DOTALL)
_PASSAGE = re.compile(r"<details><summary>brano \d+</summary>(.*?)</details>", re.DOTALL)


def blocks(sheet: str) -> dict[str, str]:
    matches = list(_BLOCK.finditer(sheet))
    found: dict[str, str] = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(sheet)
        found[match.group(1)] = sheet[match.end() : end]
    return found


def parse(block: str) -> tuple[str, list[str], list[str]]:
    """Il problema, i passi in ordine, i brani, da un blocco della scheda."""
    problem = block.split("**Problema**", 1)[1].split("**Soluzione**", 1)[0].strip()
    solution = block.split("**Soluzione**", 1)[1].split("**Materiale", 1)[0].strip()
    steps = [" ".join(m.group(2).split()) for m in _STEP.finditer(solution)]
    numbers = [int(m.group(1)) for m in _STEP.finditer(solution)]
    if numbers != list(range(1, len(numbers) + 1)):
        raise SystemExit(f"passi numerati male: {numbers}")
    passages = [p.strip() for p in _PASSAGE.findall(block) if p.strip()]
    return problem, steps, passages


def verdict(score: float) -> tuple[str, str]:
    """La regola di D129, fissata prima dei risultati."""
    if math.isnan(score):
        return INDECISO, "indeciso: RAGAS non ricava enunciati dal passo"
    if score == 1.0:
        return SUPPORTATO, f"faithfulness {score:.3f}"
    return NON_SUPPORTATO, f"faithfulness {score:.3f}"


def plan(sheet_dir: Path) -> tuple[list[str], list[dict[str, str]], dict[str, Any]]:
    """Le righe del foglio vuoto, e per ogni passo gli ingressi di RAGAS."""
    found = blocks((sheet_dir / "scheda_allineamento.md").read_text(encoding="utf-8"))
    with (sheet_dir / "codifica_fondatezza.csv").open(encoding="utf-8", newline="") as h:
        reader = csv.DictReader(h)
        columns, rows = list(reader.fieldnames or []), list(reader)
    inputs: dict[str, Any] = {}
    parsed = {code: parse(text) for code, text in found.items()}
    for row in rows:
        code, unit = row["blind_code"], row["unit"]
        match = re.fullmatch(r"passo (\d+)", unit)
        if code not in parsed or match is None:
            raise SystemExit(f"riga del foglio senza passo nella scheda: {code} {unit}")
        problem, steps, passages = parsed[code]
        index = int(match.group(1)) - 1
        if index >= len(steps):
            raise SystemExit(f"{code} {unit}: la scheda ha solo {len(steps)} passi")
        inputs[f"{code}|{unit}"] = {"problem": problem, "step": steps[index], "passages": passages}
    per_code = collections.Counter(row["blind_code"] for row in rows)
    for code, count in per_code.items():
        if count != len(parsed[code][1]):
            raise SystemExit(
                f"{code}: il foglio ha {count} passi, la scheda {len(parsed[code][1])}"
            )
    return columns, rows, inputs


async def score_all(
    inputs: dict[str, Any], done: dict[str, float], checkpoint: Path, args: argparse.Namespace
) -> dict[str, float]:
    from openai import AsyncOpenAI
    from ragas.llms.base import llm_factory
    from ragas.metrics.collections import Faithfulness

    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=args.timeout)
    llm = llm_factory(args.model, client=client, temperature=0.0, max_tokens=args.max_tokens)
    metric = Faithfulness(llm=llm)
    gate = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    scores = dict(done)

    async def one(key: str, item: dict[str, Any]) -> None:
        async with gate:
            try:
                result = await metric.ascore(
                    user_input=item["problem"],
                    response=item["step"],
                    retrieved_contexts=item["passages"],
                )
                value = float(result.value)
            # A failed step stays undecided, never a verdict.
            except Exception as error:
                print(f"errore su un passo: {type(error).__name__}", file=sys.stderr)
                return
        async with lock:
            scores[key] = value
            with checkpoint.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"key": key, "score": value}) + "\n")

    todo = [(k, v) for k, v in inputs.items() if k not in done]
    await asyncio.gather(*(one(k, v) for k, v in todo))
    return scores


def read_checkpoint(path: Path) -> dict[str, float]:
    done: dict[str, float] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
                done[record["key"]] = float(record["score"])
            except (ValueError, KeyError):
                continue
    return done


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sheet_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="nvidia/nemotron-3-super-120b-a12b")
    parser.add_argument("--only", default="", help="codici separati da virgola")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--dry-run", action="store_true", help="solo il controllo degli ingressi")
    args = parser.parse_args(argv)

    columns, rows, inputs = plan(args.sheet_dir)
    if args.only:
        wanted = set(args.only.split(","))
        rows = [r for r in rows if r["blind_code"] in wanted]
        inputs = {k: v for k, v in inputs.items() if k.split("|")[0] in wanted}
    print(f"{len(rows)} passi di {len({r['blind_code'] for r in rows})} soluzioni")
    if args.dry_run:
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / ".checkpoint_fondatezza.jsonl"
    scores = asyncio.run(score_all(inputs, read_checkpoint(checkpoint), checkpoint, args))
    filled = []
    for row in rows:
        key = f"{row['blind_code']}|{row['unit']}"
        if key in scores:
            value, note = verdict(scores[key])
        else:
            value, note = INDECISO, "indeciso: il modello non ha risposto"
        filled.append(dict(row, value=value, note=note))
    target = args.out / "codifica_fondatezza.csv"
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(filled)
    counts = collections.Counter(r["value"] or "indeciso" for r in filled)
    print(", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
