#!/usr/bin/env python3
"""La conformità al programma: ciò che ogni soluzione usa, mappato sulle voci del checklist (D130).

    python scripts/syllabus_judge.py codifiche/didattica \\
        --base-url http://127.0.0.1:8000/v1 --model nvidia/nemotron-3-super-120b-a12b \\
        --out results/codifica_automatica/programma

**Che cosa fa.** Una chiamata per soluzione. Il giudice riceve la soluzione e le
261 voci del checklist (D31; il programma sono i due libri, D128) e restituisce in
JSON ogni risultato, definizione, teorema o metodo che la soluzione usa, con il
passo e l'identificativo della voce che lo copre, oppure `null`. Un
identificativo che il checklist non contiene rende la risposta invalida: si ritenta
una volta, poi la soluzione resta senza esito.

**Fuori dal checklist non è fuori dal programma.** Il libro di teoria non ha
indice, quindi i suoi risultati mancano dalla lista (D128). Le invocazioni senza
voce si scrivono **per esteso** nel file d'uscita, perché si possano leggere, e il
capitolo 10 le riporta così.

**Gli identificativi scritti male** (D144) si riconducono alla voce che nominano
con `eval_sets/syllabus/judge_id_corrections.yaml`, prima del controllo; la
stringa `"null"` vale null. `--recover` lo applica alle risposte già scartate
(`.scartate_programma.jsonl`), senza chiamare il modello: una soluzione senza
esito lo riceve se una sua risposta scartata, corretta, vale.

**Autonomo**: gira nell'ambiente di RAGAS sul cluster (`openai`, `pyyaml`),
temperatura 0, stessa scheda della griglia didattica. Sul terminale solo conteggi.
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
CHECKLIST = REPO / "eval_sets" / "syllabus" / "checklist.yaml"
CORRECTIONS = REPO / "eval_sets" / "syllabus" / "judge_id_corrections.yaml"

_BLOCK = re.compile(r"^## ([SV]\d+)\s*$", re.MULTILINE)
_STEP = re.compile(r"^(\d+)\.\s+(.*?)(?=^\d+\.\s|\Z)", re.MULTILINE | re.DOTALL)

INSTRUCTIONS = """You read a worked solution to a university linear algebra exercise (in
Italian) and list every mathematical result it USES: a theorem, a definition, a
named property, or a method or procedure, whether or not the solution names it.
Do not list plain arithmetic.

For each one, find the entry of the course checklist below that covers it, and
give that entry's id. If no entry covers it, give null and a short name for what
was used. Use only ids that appear in the checklist, exactly as written.

COURSE CHECKLIST (id | name | kind)
{checklist}

Reply with JSON only:
{{"invocations": [{{"step": 1, "used": "short description",
  "checklist_id": "an id or null"}}, ...]}}
An empty list is allowed when the solution uses nothing but arithmetic."""


def checklist_text(checklist: dict[str, Any]) -> tuple[str, set[str]]:
    lines, ids = [], set()
    for entry in checklist["entries"]:
        ids.add(entry["id"])
        lines.append(f"{entry['id']} | {entry['name']} | {entry['kind']}")
    return "\n".join(lines), ids


def blocks(sheet: str) -> dict[str, list[str]]:
    """I passi di ogni soluzione della scheda didattica."""
    matches = list(_BLOCK.finditer(sheet))
    found: dict[str, list[str]] = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(sheet)
        body = sheet[match.end() : end]
        solution = body.split("**Soluzione**", 1)[1].split("\n*Per ogni passo:*", 1)[0]
        found[match.group(1)] = [
            " ".join(m.group(2).split()) for m in _STEP.finditer(solution.strip())
        ]
    return found


def why_invalid(reply: Any, n_steps: int, ids: set[str]) -> str | None:
    """Perché una risposta non vale, o `None` se vale."""
    try:
        if not isinstance(reply["invocations"], list):
            return "invocations non è una lista"
        for item in reply["invocations"]:
            if not 1 <= int(item["step"]) <= n_steps:
                return f"passo {item['step']} fuori da 1..{n_steps}"
            if not str(item["used"]).strip():
                return "used vuoto"
            if item["checklist_id"] is not None and item["checklist_id"] not in ids:
                return f"voce inesistente: {item['checklist_id']}"
        return None
    except (KeyError, TypeError, ValueError) as error:
        return f"forma: {type(error).__name__}"


def valid(reply: Any, n_steps: int, ids: set[str]) -> bool:
    """Ogni invocazione con un passo esistente e una voce del checklist o null."""
    return why_invalid(reply, n_steps, ids) is None


def correct(reply: Any, corrections: dict[str, str]) -> Any:
    """La risposta con gli identificativi scritti male ricondotti alla voce; il resto com'è."""
    try:
        items = [dict(item) for item in reply["invocations"]]
    except (KeyError, TypeError, ValueError):
        return reply
    for item in items:
        found = item.get("checklist_id")
        if isinstance(found, str) and found.strip().lower() in ("null", "none"):
            item["checklist_id"] = None
        elif isinstance(found, str) and found in corrections:
            item["checklist_id"] = corrections[found]
    return dict(reply, invocations=items)


def recover(
    items: dict[str, list[str]],
    ids: set[str],
    done: dict[str, Any],
    checkpoint: Path,
    corrections: dict[str, str],
) -> dict[str, Any]:
    """Le soluzioni senza esito, dalle loro risposte scartate corrette; nessuna chiamata."""
    rejected: dict[str, list[Any]] = collections.defaultdict(list)
    path = checkpoint.parent / ".scartate_programma.jsonl"
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            rejected[record["code"]].append(record["reply"])
    replies = dict(done)
    with checkpoint.open("a", encoding="utf-8") as handle:
        for code, steps in items.items():
            if code in done:
                continue
            # Dall'ultima risposta alla prima: la prima che, corretta, vale.
            for candidate in reversed(rejected.get(code, [])):
                fixed = correct(candidate, corrections)
                if valid(fixed, len(steps), ids):
                    replies[code] = fixed
                    handle.write(
                        json.dumps({"code": code, "reply": fixed, "corrected": True}) + "\n"
                    )
                    break
    return replies


async def judge_all(
    items: dict[str, list[str]],
    text: str,
    ids: set[str],
    done: dict[str, Any],
    checkpoint: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=args.timeout)
    gate, lock, replies = asyncio.Semaphore(args.concurrency), asyncio.Lock(), dict(done)
    head = INSTRUCTIONS.format(checklist=text)

    async def one(code: str, steps: list[str]) -> None:
        numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))
        reply: Any = None
        async with gate:
            for _ in range(2):
                try:
                    response = await client.chat.completions.create(
                        model=args.model,
                        messages=[{"role": "user", "content": f"{head}\n\nSOLUTION\n{numbered}"}],
                        temperature=0.0,
                        max_tokens=args.max_tokens,
                        response_format={"type": "json_object"},
                    )
                    candidate = json.loads(response.choices[0].message.content or "")
                except Exception as error:
                    print(f"errore su una soluzione: {type(error).__name__}", file=sys.stderr)
                    continue
                candidate = correct(candidate, args.corrections_map)
                reason = why_invalid(candidate, len(steps), ids)
                if reason is None:
                    reply = candidate
                    break
                # Solo diagnosi: la risposta scartata e il motivo, mai un verdetto.
                async with lock:
                    with (checkpoint.parent / ".scartate_programma.jsonl").open(
                        "a", encoding="utf-8"
                    ) as handle:
                        handle.write(
                            json.dumps({"code": code, "reason": reason, "reply": candidate}) + "\n"
                        )
        async with lock:
            replies[code] = reply
            with checkpoint.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"code": code, "reply": reply}) + "\n")

    await asyncio.gather(*(one(c, s) for c, s in items.items() if c not in done))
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


def rows(replies: dict[str, Any], codes: list[str]) -> list[dict[str, str]]:
    """Una riga per invocazione; una riga senza esito per la soluzione che non ne ha."""
    out = []
    for code in codes:
        reply = replies.get(code)
        if reply is None:
            out.append(
                {
                    "blind_code": code,
                    "step": "",
                    "used": "",
                    "checklist_id": "",
                    "in_checklist": "",
                    "note": "indeciso: nessuna risposta valida",
                }
            )
            continue
        if not reply["invocations"]:
            # Solo aritmetica: una riga lo dice, o la soluzione sparirebbe dal file.
            out.append(
                {
                    "blind_code": code,
                    "step": "",
                    "used": "",
                    "checklist_id": "",
                    "in_checklist": "",
                    "note": "nessuna invocazione",
                }
            )
        for item in reply["invocations"]:
            found = item["checklist_id"]
            out.append(
                {
                    "blind_code": code,
                    "step": str(item["step"]),
                    "used": " ".join(str(item["used"]).split()),
                    "checklist_id": found or "",
                    "in_checklist": "1" if found else "0",
                    "note": "giudice LLM",
                }
            )
    return out


def main(argv: list[str] | None = None) -> int:
    import yaml

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sheet_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checklist", type=Path, default=CHECKLIST)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="nvidia/nemotron-3-super-120b-a12b")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--corrections", type=Path, default=CORRECTIONS)
    parser.add_argument(
        "--recover", action="store_true", help="only re-read rejected replies; no model calls"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    text, ids = checklist_text(yaml.safe_load(args.checklist.read_text(encoding="utf-8")))
    args.corrections_map = yaml.safe_load(args.corrections.read_text(encoding="utf-8"))["entries"]
    items = blocks((args.sheet_dir / "scheda_didattica.md").read_text(encoding="utf-8"))
    print(f"{len(items)} soluzioni, {len(ids)} voci del checklist")
    if args.dry_run:
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / ".checkpoint_programma.jsonl"
    done = read_checkpoint(checkpoint)
    if args.recover:
        replies = recover(items, ids, done, checkpoint, args.corrections_map)
    else:
        replies = asyncio.run(judge_all(items, text, ids, done, checkpoint, args))
    table = rows(replies, sorted(items))
    columns = ["blind_code", "step", "used", "checklist_id", "in_checklist", "note"]
    with (args.out / "invocazioni.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(table)
    counts = collections.Counter(r["in_checklist"] or "indeciso" for r in table)
    print(f"{len(table)} righe: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
