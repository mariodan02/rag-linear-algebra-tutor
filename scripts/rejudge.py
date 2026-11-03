#!/usr/bin/env python3
"""Judge again, in a run's checkpoint, the items the judge refused on a malformed reply (D136).

    python scripts/rejudge.py \\
        experiments/rq5_open_vs_commercial/commercial_no_retrieval.yaml \\
        path/to/.checkpoint-<hash>.jsonl [more checkpoints...] --threads 8

**Why.** Until D136 the judge refused a reply whose `steps` list carried stray
values beside the judgements --- Nemotron's echo of its own keys --- and
abstained on the item. The judgements were in the reply, but no run kept it, so
the only way to recover them is to ask the judge again, at temperature 0, for
those items and no others.

**What moves, and what does not.** For each item whose judge rationale matches
`--pattern`, the solution is rebuilt from the steps the checkpoint kept, the
judge is asked with the problem as the harness gave it, and
`gal_harness.apply_judgement` replaces the judge's fields only. The solution,
the claims, the CAS record and every CAS count are copied as they were. Every
other item is copied unchanged.

**Where it writes.** Beside each input, never over it: `.checkpoint-<hash>.rejudged.<rest>`,
so every reader that globs `.checkpoint-*` still finds it and the name keeps
the hash and the caps it is parsed for; plus `<that name>.manifest.json` with
the source's digest, this commit, and the counts. One line per item, the last
the source held for it, in the source's order. It refuses to overwrite.

**Only the judge is built**, from the config's `validator_backend` and
`validator` (`judge_raw_probe.build_judge`), never its generator. Every thesis
run used this same judge: local Nemotron, the same rubric, JSON mode,
temperature 0 (checked on their manifests, 2026-09-29).

Two checkpoint shapes are read: a GAL harness line (`result`, `records`,
`claims`, `steps`) and an RQ2 line (the same four, one per attempt). A U-MATH
checkpoint is neither and is refused.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from linalg_rag.evaluation.aggregation import CorrectnessRecord  # noqa: E402
from linalg_rag.evaluation.gal_evalset import load_gal_items  # noqa: E402
from linalg_rag.evaluation.gal_harness import (  # noqa: E402
    GalClaimRow,
    GalResult,
    GalStepRow,
    ItemOutputs,
    apply_judgement,
    load_problem_text,
)
from linalg_rag.types import (  # noqa: E402
    ComponentProvenance,
    EvaluationItem,
    Solution,
    SolutionStep,
)

DEFAULT_PATTERN = "a `steps` entry is not an object"


def _probe_module() -> Any:
    path = _ROOT / "scripts" / "judge_raw_probe.py"
    spec = importlib.util.spec_from_file_location("judge_raw_probe", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def output_name(source: Path) -> Path:
    """`.checkpoint-<hash>.<rest>` -> `.checkpoint-<hash>.rejudged.<rest>`."""
    name, count = re.subn(r"^(\.checkpoint-[^.]+)\.", r"\1.rejudged.", source.name)
    if count != 1 or source.name.startswith(".checkpoint-umath"):
        raise SystemExit(f"{source.name} is not a GAL or RQ2 checkpoint name")
    if ".rejudged." in source.name:
        raise SystemExit(f"{source.name} has been judged again already")
    return source.with_name(name)


def last_lines(lines: Sequence[str]) -> list[dict[str, Any]]:
    """The last line of each item, in the order items first appear, as the readers take it."""
    order: list[str] = []
    last: dict[str, dict[str, Any]] = {}
    for line in lines:
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue  # a truncated tail, which every reader drops too
        item_id = payload.get("item_id") or (payload.get("result") or {}).get("item_id")
        if not item_id:
            continue
        if item_id not in last:
            order.append(item_id)
        last[item_id] = payload
    return [last[i] for i in order]


def _outputs(result: Any, records: Any, claims: Any, steps: Any) -> ItemOutputs:
    return (
        GalResult.model_validate(result),
        [CorrectnessRecord.model_validate(r) for r in records],
        [GalClaimRow.model_validate(r) for r in claims],
        [GalStepRow.model_validate(r) for r in steps],
    )


def _dump(outputs: ItemOutputs) -> tuple[Any, Any, Any, Any]:
    result, records, claims, steps = outputs
    return (
        result.model_dump(mode="json"),
        [r.model_dump(mode="json") for r in records],
        [r.model_dump(mode="json") for r in claims],
        [r.model_dump(mode="json") for r in steps],
    )


def solution_of(outputs: ItemOutputs) -> Solution:
    """The generator's steps as the checkpoint kept them: what the judge was shown."""
    result, _, _, steps = outputs
    return Solution(
        solution_id=result.solution_id or f"rejudge-{result.item_id}",
        item_id=result.item_id,
        steps=tuple(
            SolutionStep(step_index=r.step_index, statement=r.statement, is_final=r.is_final)
            for r in sorted(steps, key=lambda r: r.step_index)
        ),
        provenance=ComponentProvenance(
            component="agent", implementation="checkpoint", config_hash="0" * 64
        ),
    )


Judge = Callable[[EvaluationItem, Solution], Any]


def rejudge_line(
    payload: dict[str, Any], judge: Judge, items: dict[str, EvaluationItem], pattern: str
) -> tuple[dict[str, Any], int, int]:
    """One line with its refused judgements asked again: (line, asked, read now)."""
    attempts = "attempts" in payload
    keys = (
        ("results", "records", "claims", "steps")
        if attempts
        else ("result", "records", "claims", "steps")
    )
    blocks = (
        list(zip(*(payload[k] for k in keys), strict=True))
        if attempts
        else [tuple(payload[k] for k in keys)]
    )
    asked = read = 0
    new_blocks = []
    for block in blocks:
        outputs = _outputs(*block)
        if pattern in (outputs[0].judge_rationale or "") and outputs[3]:
            item = items[outputs[0].item_id]
            report = judge(item, solution_of(outputs))
            outputs = apply_judgement(outputs, report)
            asked += 1
            read += not (report.rationale or "").startswith("judge abstained")
            new_blocks.append(_dump(outputs))
        else:
            new_blocks.append(block)
    line = dict(payload)
    if attempts:
        for index, key in enumerate(keys):
            line[key] = [b[index] for b in new_blocks]
    else:
        for index, key in enumerate(keys):
            line[key] = new_blocks[0][index]
    return line, asked, read


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path, help="a config naming validator_backend and validator")
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--pattern", default=DEFAULT_PATTERN)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--items", type=Path, default=_ROOT / "eval_sets/gal/items.yaml")
    parser.add_argument("--content-root", type=Path, default=_ROOT / "eval_sets/gal")
    args = parser.parse_args(argv)

    targets = [(source, output_name(source)) for source in args.checkpoints]
    for _, out in targets:
        if out.exists():
            raise SystemExit(f"{out} exists: judged again already, refusing to overwrite")

    items = {item.item_id: item for item in load_gal_items(args.items)}
    _, judge, _ = _probe_module().build_judge(args.config)

    def ask(item: EvaluationItem, solution: Solution) -> Any:
        return judge.validate(item, solution, problem=load_problem_text(item, args.content_root))

    commit = _commit()
    for source, out in targets:
        started = dt.datetime.now(dt.UTC).isoformat()
        payloads = last_lines(source.read_text(encoding="utf-8").splitlines())
        with ThreadPoolExecutor(max_workers=args.threads) as pool:
            done = list(pool.map(lambda p: rejudge_line(p, ask, items, args.pattern), payloads))
        out.write_text("".join(json.dumps(line) + "\n" for line, _, _ in done), encoding="utf-8")
        asked = sum(a for _, a, _ in done)
        read = sum(r for _, _, r in done)
        manifest = {
            "source": str(source),
            "source_sha256": _sha256(source),
            "output_sha256": _sha256(out),
            "commit": commit,
            "judge_config": str(args.config),
            "pattern": args.pattern,
            "items": len(done),
            "judgements_asked_again": asked,
            "read_now": read,
            "still_refused": asked - read,
            "started": started,
            "finished": dt.datetime.now(dt.UTC).isoformat(),
        }
        out.with_name(out.name + ".manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"{source.name}: {len(done)} item, rigiudicati {asked}, letti ora {read} -> {out.name}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
