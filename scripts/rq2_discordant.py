#!/usr/bin/env python3
"""RQ2's discordant items read by a person, blind to the arm (D145).

    python scripts/rq2_discordant.py sheet [--out codifiche/rq2_discordanti]
    python scripts/rq2_discordant.py result [--out codifiche/rq2_discordanti]

**What is read.** The items on which the validator's verdicts on the loop and on
the control disagree: the cell of D121 (the validator, the fully-verifiable
stratum, the items all three arms received, the attempt each arm returned),
decided in both arms, sound in exactly one. These are the only items that move
the paired test, so a person reading them answers the question the verdict
answers, with the validator taken out.

**How it is kept blind.** `sheet` writes a page with the two solutions of each
item as A and B, in an order drawn per item from a fixed seed, under a code that
names neither the item nor the arm; the arm, the item and the validator's
verdicts go to a separate key. The page asks the validator's question --- is the
whole solution correct? --- and the person downloads the answers as a CSV.

**What `result` reports.** The four cells (correct only with the loop, only in
the control, in both, in neither), the exact McNemar test on the two discordant
cells, and how often the person agrees with the validator on these items. The
same counts with the solutions marked ``[autocorretto]`` read as correct, the
lenient reading the coder's notes allow. These items were selected by the
validator's disagreement, so its agreement here is not its error rate on the set.

Everything is written under ``codifiche/``, which git ignores: the page carries the
problems and the books' solutions (D47).
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import random
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from linalg_rag.evaluation.gal_evalset import load_gal_items  # noqa: E402

SEED = 20261030
LOOP, CONTROL = "ciclo", "controllo"
LENIENT_MARK = "[autocorretto]"


def _script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, _ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def discordant(rq2: Any, loaded: Mapping[str, Any]) -> list[tuple[str, str]]:
    """(item, arm the validator called sound) for the loop against the control."""
    loop, control = loaded[rq2.LOOP], loaded[rq2.CONTROL]
    found = []
    for item_id in rq2.common_items(loaded):
        a, b = loop.items[item_id], control.items[item_id]
        if a.stratum != "fully_verifiable":
            continue
        x, y = a.correct.get("llm_judge"), b.correct.get("llm_judge")
        if x is True and y is False:
            found.append((item_id, LOOP))
        elif x is False and y is True:
            found.append((item_id, CONTROL))
    return found


def _steps(rows: list[dict[str, Any]]) -> list[str]:
    return [str(r["statement"]) for r in sorted(rows, key=lambda r: r["step_index"])]


def sheet(out: Path) -> None:
    rq2 = _script("rq2_report")
    loaded = rq2.load(_ROOT / "results", probes=False)
    items = {i.item_id: i for i in load_gal_items(_ROOT / "eval_sets/gal/items.yaml")}
    root = _ROOT / "eval_sets/gal"
    control_lines = {}
    for line in loaded[rq2.CONTROL].checkpoint.read_text(encoding="utf-8").splitlines():
        if line.strip():
            payload = json.loads(line)
            control_lines[payload["result"]["item_id"]] = payload
    rng = random.Random(SEED)
    data, key = [], []
    for n, (item_id, sound) in enumerate(discordant(rq2, loaded), 1):
        item = items[item_id]
        scored = loaded[rq2.LOOP].scored[item_id]
        control = control_lines[item_id]
        solutions = {LOOP: _steps(scored["steps"][-1]), CONTROL: _steps(control["steps"])}
        rationale = {
            LOOP: scored["results"][-1]["judge_rationale"],
            CONTROL: control["result"]["judge_rationale"],
        }
        order = [LOOP, CONTROL]
        rng.shuffle(order)
        code = f"D{n:02d}"
        book = item.reference_solution_ref
        data.append(
            {
                "code": code,
                "problem": item.problem_ref.resolve(root).read_text(encoding="utf-8"),
                "book": book.resolve(root).read_text(encoding="utf-8") if book else "",
                "A": solutions[order[0]],
                "B": solutions[order[1]],
            }
        )
        key.append(
            {
                "codice": code,
                "item": item_id,
                "A": order[0],
                "B": order[1],
                "validatore_corretta_solo_in": sound,
                "motivazione_validatore_ciclo": rationale[LOOP],
                "motivazione_validatore_controllo": rationale[CONTROL],
            }
        )
    out.mkdir(parents=True, exist_ok=True)
    with (out / "chiave.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(key[0]))
        writer.writeheader()
        writer.writerows(key)
    template = (_ROOT / "scripts" / "rq2_discordant_sheet.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    (out / "foglio.html").write_text(template.replace("__DATA__", payload), encoding="utf-8")
    print(f"{len(data)} item -> {out}")


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n
    return float(min(1.0, 2 * tail))


def tally(
    key: list[dict[str, str]], coding: Mapping[tuple[str, str], dict[str, str]], *, lenient: bool
) -> dict[str, int]:
    """The four cells, and the person's agreement with the validator's pick."""
    cells = {"loop_only": 0, "control_only": 0, "both": 0, "neither": 0, "agree": 0}
    for row in key:
        correct = {}
        for side in "AB":
            answer = coding[(row["codice"], side)]
            ok = answer["corretta"] == "sì"
            if lenient and LENIENT_MARK in answer["note"]:
                ok = True
            correct[row[side]] = ok
        loop, control = correct[LOOP], correct[CONTROL]
        if loop and control:
            cells["both"] += 1
        elif loop:
            cells["loop_only"] += 1
        elif control:
            cells["control_only"] += 1
        else:
            cells["neither"] += 1
        pick = row["validatore_corretta_solo_in"]
        cells["agree"] += int(correct[pick] and not correct[LOOP if pick == CONTROL else CONTROL])
    return cells


def result(out: Path) -> None:
    with (out / "chiave.csv").open(encoding="utf-8") as handle:
        key = list(csv.DictReader(handle))
    with (out / "codifica.csv").open(encoding="utf-8") as handle:
        coding = {(r["codice"], r["soluzione"]): r for r in csv.DictReader(handle)}
    missing = [r["codice"] for r in key for s in "AB" if not coding.get((r["codice"], s))]
    if missing:
        raise SystemExit(f"soluzioni senza risposta: {missing}")

    def said_correct(row: dict[str, str], *, picked: bool) -> bool:
        """The coder's answer on the solution the validator accepted, or rejected."""
        first = row["A"] == row["validatore_corretta_solo_in"]
        side = "A" if first == picked else "B"
        return coding[(row["codice"], side)]["corretta"] == "sì"

    for lenient in (False, True):
        cells = tally(key, coding, lenient=lenient)
        p = mcnemar_exact(cells["loop_only"], cells["control_only"])
        accepted = sum(said_correct(r, picked=True) for r in key)
        rejected = sum(said_correct(r, picked=False) for r in key)
        reading = "con [autocorretto] come corrette" if lenient else "come scritto"
        print(
            f"{reading}: solo ciclo {cells['loop_only']}, solo controllo {cells['control_only']}, "
            f"entrambe {cells['both']}, nessuna {cells['neither']}; McNemar esatto p = {p:.3f}"
        )
        if not lenient:
            print(
                f"  validatore: delle {len(key)} accettate ne giudichi corrette {accepted}, "
                f"delle {len(key)} bocciate {rejected}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("sheet", "result"))
    parser.add_argument("--out", type=Path, default=_ROOT / "codifiche/rq2_discordanti")
    args = parser.parse_args(argv)
    sheet(args.out) if args.action == "sheet" else result(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
