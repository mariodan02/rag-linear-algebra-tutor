#!/usr/bin/env python3
"""La griglia didattica degli undici indicatori, codificata da un giudice LLM (D129).

    python scripts/didactic_judge.py codifiche/didattica \\
        --base-url http://127.0.0.1:8000/v1 --model nvidia/nemotron-3-super-120b-a12b \\
        --out results/codifica_automatica/didattica

**Che cosa fa.** Una chiamata per soluzione. Il giudice riceve il problema, i passi
numerati e la griglia di D123 --- definizione e istruzioni di ogni indicatore,
**copiate dalla rubrica** (`eval_sets/didactic/rubric.yaml`), le stesse che la
pagina mostrava all'autore --- e risponde in JSON: cinque indicatori per ogni
passo, sei per la soluzione, 1 presente e 0 assente, come il foglio umano.

**Stessi ingressi della codifica umana**, letti dalla stessa scheda, e lo script
si ferma se la scheda e il foglio vuoto non hanno gli stessi passi. La
correttezza matematica non si giudica: la rubrica lo dice per `correctness`, e il
prompt lo ripete.

**Una risposta malformata non diventa un voto.** Si ritenta una volta; se anche la
seconda non ha tutti gli indicatori per tutti i passi, con valori 0 o 1, le caselle
di quella soluzione restano vuote, con la ragione, fuori da ogni tasso.

**Autonomo**: gira nell'ambiente di RAGAS sul cluster (`openai`, `pyyaml`), senza il
pacchetto del repository. Temperatura 0. Sul terminale solo conteggi.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
RUBRIC = REPO / "eval_sets" / "didactic" / "rubric.yaml"

_BLOCK = re.compile(r"^## ([SV]\d+)\s*$", re.MULTILINE)
_STEP = re.compile(r"^(\d+)\.\s+(.*?)(?=^\d+\.\s|\Z)", re.MULTILINE | re.DOTALL)

INSTRUCTIONS = """You are coding the didactic quality of a worked solution to a university
linear algebra exercise, written in Italian for a first-year student. You apply
a fixed grid of indicators, each coded 1 (present) or 0 (absent).

Rules:
- Code what the text shows. Do not re-check the mathematics: a wrong result can
  still be clear, specific and justified. Mathematical correctness is measured
  elsewhere.
- Step indicators are coded for every numbered step, on that step alone.
- Solution indicators are coded once, on the whole solution.

THE GRID
{grid}

Reply with JSON only, with exactly this shape:
{{"steps": [{{"step": 1, {step_keys}}}, ...one object per step, in order...],
 "solution": {{{solution_keys}}}}}
Every value is 0 or 1. There are {n_steps} steps."""


def grid(rubric: dict[str, Any]) -> tuple[str, list[str], list[str]]:
    """Il testo della griglia per il prompt, e gli indicatori di passo e di soluzione."""
    lines, per_step, per_solution = [], [], []
    for item in rubric["indicators"]:
        (per_step if item["scope"] == "step" else per_solution).append(item["id"])
        text = f"- {item['id']} ({item['scope']}): {item['definition']} {item['coder_guidance']}"
        if item.get("linear_algebra_note") and item["id"] != "citation":
            text += f" {item['linear_algebra_note']}"
        lines.append(" ".join(text.split()))
    return "\n".join(lines), per_step, per_solution


def blocks(sheet: str) -> dict[str, tuple[str, list[str]]]:
    """Problema e passi di ogni soluzione della scheda didattica."""
    matches = list(_BLOCK.finditer(sheet))
    found: dict[str, tuple[str, list[str]]] = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(sheet)
        body = sheet[match.end() : end]
        problem = body.split("**Problema**", 1)[1].split("**Soluzione**", 1)[0].strip()
        solution = body.split("**Soluzione**", 1)[1].split("\n*Per ogni passo:*", 1)[0]
        steps = [" ".join(m.group(2).split()) for m in _STEP.finditer(solution.strip())]
        found[match.group(1)] = (problem, steps)
    return found


def prompt(
    problem: str, steps: list[str], text: str, per_step: list[str], per_sol: list[str]
) -> str:
    head = INSTRUCTIONS.format(
        grid=text,
        step_keys=", ".join(f'"{k}": 0' for k in per_step),
        solution_keys=", ".join(f'"{k}": 0' for k in per_sol),
        n_steps=len(steps),
    )
    numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))
    return f"{head}\n\nPROBLEM\n{problem}\n\nSOLUTION\n{numbered}"


def valid(reply: Any, n_steps: int, per_step: list[str], per_sol: list[str]) -> bool:
    """Tutti gli indicatori, per tutti i passi, con valori 0 o 1: altrimenti niente voto."""
    try:
        steps, solution = reply["steps"], reply["solution"]
        if len(steps) != n_steps:
            return False
        for index, step in enumerate(steps, 1):
            if int(step.get("step", index)) != index:
                return False
            if any(step.get(k) not in (0, 1) for k in per_step):
                return False
        return all(solution.get(k) in (0, 1) for k in per_sol)
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


async def judge_all(
    items: dict[str, tuple[str, list[str]]],
    text: str,
    per_step: list[str],
    per_sol: list[str],
    done: dict[str, Any],
    checkpoint: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=args.timeout)
    gate, lock, replies = asyncio.Semaphore(args.concurrency), asyncio.Lock(), dict(done)

    async def one(code: str, problem: str, steps: list[str]) -> None:
        message = prompt(problem, steps, text, per_step, per_sol)
        reply: Any = None
        async with gate:
            for _ in range(2):
                try:
                    response = await client.chat.completions.create(
                        model=args.model,
                        messages=[{"role": "user", "content": message}],
                        temperature=0.0,
                        max_tokens=args.max_tokens,
                        response_format={"type": "json_object"},
                    )
                    candidate = json.loads(response.choices[0].message.content or "")
                except Exception as error:
                    print(f"errore su una soluzione: {type(error).__name__}", file=sys.stderr)
                    continue
                if valid(candidate, len(steps), per_step, per_sol):
                    reply = candidate
                    break
        async with lock:
            replies[code] = reply
            with checkpoint.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"code": code, "reply": reply}) + "\n")

    await asyncio.gather(*(one(c, p, s) for c, (p, s) in items.items() if c not in done))
    return replies


def read_checkpoint(path: Path) -> dict[str, Any]:
    done: dict[str, Any] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
                if record.get("reply") is not None:
                    done[record["code"]] = record["reply"]
            except (ValueError, KeyError):
                continue
    return done


def fill(rows: list[dict[str, str]], replies: dict[str, Any]) -> list[dict[str, str]]:
    filled = []
    for row in rows:
        reply = replies.get(row["blind_code"])
        value, note = "", "indeciso: il giudice non ha dato una risposta completa"
        if reply is not None:
            if row["unit"] == "soluzione":
                value = str(reply["solution"][row["indicator"]])
            else:
                index = int(row["unit"].split()[1]) - 1
                value = str(reply["steps"][index][row["indicator"]])
            note = "giudice LLM"
        filled.append(dict(row, value=value, note=note))
    return filled


def main(argv: list[str] | None = None) -> int:
    import yaml

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sheet_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rubric", type=Path, default=RUBRIC)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="nvidia/nemotron-3-super-120b-a12b")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    text, per_step, per_sol = grid(yaml.safe_load(args.rubric.read_text(encoding="utf-8")))
    items = blocks((args.sheet_dir / "scheda_didattica.md").read_text(encoding="utf-8"))
    with (args.sheet_dir / "codifica_didattica.csv").open(encoding="utf-8", newline="") as h:
        reader = csv.DictReader(h)
        columns, rows = list(reader.fieldnames or []), list(reader)
    expected = collections.Counter(
        (r["blind_code"], r["unit"]) for r in rows if r["unit"] != "soluzione"
    )
    for code, (_, steps) in items.items():
        units = {u for (c, u) in expected if c == code}
        if units != {f"passo {i}" for i in range(1, len(steps) + 1)}:
            raise SystemExit(f"{code}: scheda e foglio non hanno gli stessi passi")
    print(f"{len(items)} soluzioni, {len(rows)} caselle")
    if args.dry_run:
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / ".checkpoint_didattica.jsonl"
    replies = asyncio.run(
        judge_all(items, text, per_step, per_sol, read_checkpoint(checkpoint), checkpoint, args)
    )
    filled = fill(rows, replies)
    with (args.out / "codifica_didattica.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(filled)
    counts = collections.Counter(r["value"] or "indeciso" for r in filled)
    print(", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
