#!/usr/bin/env python3
"""L'aderenza al metodo del libro, giudicata da un LLM (D142).

    python scripts/method_judge.py ~/codifica-metodo/run \\
        --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3.6-35B-A3B \\
        --extra-body '{"chat_template_kwargs": {"enable_thinking": true}}' \\
        --out ~/codifica-metodo/uscite

**Che cosa fa.** Una chiamata per soluzione. Il giudice riceve il problema, la
soluzione svolta del libro e i passi generati, letti da `ingressi_metodo.jsonl`
(scritto da `scripts/method_sheet.py`), e risponde in JSON: il metodo del libro,
quello della soluzione, e un verdetto fra `same`, `different` e `not_comparable`.
Non sa da quale braccio viene la soluzione: l'ingresso non lo porta.

**Una risposta malformata non diventa un verdetto.** Si ritenta una volta; poi la
riga resta vuota, con la ragione, fuori da ogni tasso.

**Il ragionamento.** Con `enable_thinking` il modello può scrivere il suo
ragionamento prima del JSON, dentro `<think>...</think>` se il server non lo
separa: si legge l'ultimo oggetto JSON della risposta, e nient'altro.

**Anche da un fornitore ospitato** (`--base-url`, `--api-key-env`, il fornitore
fissato in `--extra-body`). Ogni chiamata registra nel checkpoint i token e il
fornitore che ha risposto; con `--price-in`/`--price-out` la spesa si somma, e
`--budget-usd` ferma le chiamate al tetto: un item saltato non entra nel
checkpoint e resta da fare al prossimo avvio, che riparte dalla spesa registrata.

**Autonomo**: gira nell'ambiente di RAGAS sul cluster (`openai`), senza il
pacchetto del repository. Temperatura 0. Sul terminale solo conteggi.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import csv
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

VERDICTS = ("same", "different", "not_comparable")
#: La spesa accumulata in questo processo, in dollari (una cella: la tocca la coroutine).
spent = [0.0]

INSTRUCTIONS = """You compare two worked solutions to the same university linear algebra
exercise, both in Italian: the TEXTBOOK solution, written by the course's
lecturer, and a GENERATED solution. The question is only whether the generated
solution uses the same METHOD as the textbook, that is, the same solving
strategy. Do not judge whether either solution is correct, and ignore notation,
wording, order of presentation and level of detail.

- "same": the solving strategy is the same and only a technical detail differs,
  such as the rule used to compute the same determinant or the way the same
  system, line or plane is written. Calculation errors do not change the method.
- "different": the solution reaches the answer by another strategy: another
  theorem, construction or algorithm, or a direct computation where the textbook
  infers the result from an earlier point, or the reverse.
- "not_comparable": the generated solution answers a different question from the
  one the textbook solution answers.

If the question has several parts, count it as a different method when any part
uses a different strategy. Judge only the steps that answer the question asked:
extra steps that redo an earlier point or are not needed do not change the
method.

Reply with JSON only, with exactly this shape:
{"book_method": "a few words", "solution_method": "a few words",
 "verdict": "same" | "different" | "not_comparable"}"""


def prompt(problem: str, book: str, steps: list[str]) -> str:
    numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))
    return (
        f"{INSTRUCTIONS}\n\nPROBLEM\n{problem}\n\nTEXTBOOK SOLUTION\n{book}"
        f"\n\nGENERATED SOLUTION\n{numbered}"
    )


def parse(content: str) -> Any:
    """L'ultimo oggetto JSON della risposta, dopo un eventuale ragionamento."""
    text = content.rsplit("</think>", 1)[-1]
    end = text.rfind("}")
    start = text.rfind("{", 0, end)
    while start >= 0:
        try:
            return json.loads(text[start : end + 1])
        except ValueError:
            start = text.rfind("{", 0, start)
    raise ValueError("no JSON object in the reply")


def valid(reply: Any) -> bool:
    """Un verdetto fra i tre, e i due metodi come testo: altrimenti niente verdetto."""
    try:
        return (
            reply["verdict"] in VERDICTS
            and isinstance(reply["book_method"], str)
            and isinstance(reply["solution_method"], str)
        )
    except (KeyError, TypeError):
        return False


async def judge_all(
    inputs: list[dict[str, Any]],
    done: dict[str, Any],
    checkpoint: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    from openai import AsyncOpenAI

    key = os.environ.get(args.api_key_env, "") if args.api_key_env else "EMPTY"
    if args.api_key_env and not key:
        raise SystemExit(f"{args.api_key_env} is not set")
    client = AsyncOpenAI(base_url=args.base_url, api_key=key, timeout=args.timeout)
    gate, lock, replies = asyncio.Semaphore(args.concurrency), asyncio.Lock(), dict(done)
    extra = json.loads(args.extra_body) if args.extra_body else None

    async def one(record: dict[str, Any]) -> None:
        message = prompt(record["problem"], record["book"], record["steps"])
        reply: Any = None
        calls: list[dict[str, Any]] = []
        async with gate:
            for _ in range(2):
                # Il tetto si controlla prima di ogni chiamata: la si salta, e
                # l'item resta da fare, invece di spendere oltre il permesso.
                if args.budget_usd and spent[0] >= args.budget_usd:
                    break
                try:
                    response = await client.chat.completions.create(
                        model=args.model,
                        messages=[{"role": "user", "content": message}],
                        temperature=0.0,
                        max_tokens=args.max_tokens,
                        extra_body=extra,
                    )
                    used = response.usage
                    call = {
                        "prompt_tokens": used.prompt_tokens if used else None,
                        "completion_tokens": used.completion_tokens if used else None,
                        "model": response.model,
                        "provider": (response.model_extra or {}).get("provider"),
                    }
                    calls.append(call)
                    spent[0] += cost(call, args)
                    candidate = parse(response.choices[0].message.content or "")
                except Exception as error:
                    print(f"errore su una soluzione: {type(error).__name__}", file=sys.stderr)
                    continue
                if valid(candidate):
                    reply = candidate
                    break
        async with lock:
            replies[record["code"]] = reply
            if reply is None and not calls:
                return  # nessuna chiamata fatta (tetto): l'item resta da fare
            with checkpoint.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps({"code": record["code"], "reply": reply, "calls": calls}) + "\n"
                )

    await asyncio.gather(*(one(r) for r in inputs if r["code"] not in done))
    return replies


def cost(call: Mapping[str, Any], args: argparse.Namespace) -> float:
    """Dollari di una chiamata ai prezzi dichiarati per milione di token; 0 senza prezzi."""
    tokens_in = call.get("prompt_tokens") or 0
    tokens_out = call.get("completion_tokens") or 0
    return float(tokens_in * args.price_in + tokens_out * args.price_out) / 1e6


def checkpoint_cost(path: Path, args: argparse.Namespace) -> float:
    """Quanto le chiamate gia' registrate sono costate: il tetto vale anche fra due avvii."""
    total = 0.0
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                total += sum(cost(c, args) for c in json.loads(line).get("calls", []))
            except (ValueError, AttributeError, TypeError):
                continue
    return total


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
        if reply is None:
            filled.append(dict(row, note="indeciso: il giudice non ha dato una risposta valida"))
            continue
        filled.append(
            dict(
                row,
                verdict=reply["verdict"],
                book_method=" ".join(reply["book_method"].split()),
                solution_method=" ".join(reply["solution_method"].split()),
                note="giudice LLM",
            )
        )
    return filled


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sheet_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--extra-body", default="", help="JSON passed to the server as is")
    parser.add_argument("--only", default="", help="comma-separated codes, for a trial")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument(
        "--api-key-env", default="", help="env var with the key; none for a local server"
    )
    parser.add_argument("--price-in", type=float, default=0.0, help="USD per million input tokens")
    parser.add_argument(
        "--price-out", type=float, default=0.0, help="USD per million output tokens"
    )
    parser.add_argument(
        "--budget-usd", type=float, default=0.0, help="stop calling past this; 0 = none"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    # split("\n"), non splitlines(): un testo puo' portare U+2028, che splitlines spezza.
    lines = (args.sheet_dir / "ingressi_metodo.jsonl").read_text(encoding="utf-8").split("\n")
    inputs = [json.loads(line) for line in lines if line.strip()]
    with (args.sheet_dir / "codifica_metodo.csv").open(encoding="utf-8", newline="") as h:
        reader = csv.DictReader(h)
        columns, rows = list(reader.fieldnames or []), list(reader)
    if [r["code"] for r in inputs] != [r["blind_code"] for r in rows]:
        raise SystemExit("ingressi e foglio non hanno gli stessi codici, nello stesso ordine")
    if args.only:
        wanted = set(args.only.split(","))
        inputs = [r for r in inputs if r["code"] in wanted]
        rows = [r for r in rows if r["blind_code"] in wanted]
    print(f"{len(inputs)} soluzioni")
    if args.dry_run:
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / ".checkpoint_metodo.jsonl"
    spent[0] = checkpoint_cost(checkpoint, args)
    replies = asyncio.run(judge_all(inputs, read_checkpoint(checkpoint), checkpoint, args))
    if args.price_in or args.price_out:
        print(f"spesa registrata: {checkpoint_cost(checkpoint, args):.4f} USD")
    filled = fill(rows, replies)
    with (args.out / "codifica_metodo.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(filled)
    counts = collections.Counter(r["verdict"] or "indeciso" for r in filled)
    print(", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
