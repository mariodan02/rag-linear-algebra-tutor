#!/usr/bin/env python3
"""Judge again the solutions a run's judge refused, and keep what the model wrote (D133).

    python scripts/judge_raw_probe.py \\
        experiments/rq5_open_vs_commercial/commercial_no_retrieval.yaml \\
        --checkpoint results/rq5_commercial_no_retrieval/.checkpoint-<hash>.jsonl \\
        --n 20 --out results/judge_raw_probe

**A diagnosis, not a measurement.** The runs of September 2026 abstained on 7 to
17% of the items with "a `steps` entry is not an object", and none kept the reply,
so nobody could tell whether the model broke the format or the parser was too
strict. This reads the refused items from a run's checkpoint --- the steps as the
generator wrote them, the problem as the harness gave it --- asks the same judge
again, and writes **every** reply verbatim, read or refused. Nothing it prints is
a thesis figure.

**Only the judge is built.** The config's `validator_backend` and `validator`,
never its `llm_backend`: in the commercial arm that is a paid endpoint, and the
diagnosis has no use for it. A config that names no `validator_backend` is
refused rather than falling back to the generator's.

The solutions are read, never regenerated. The reply is kept by wrapping the
backend, so the judge's own code runs unchanged.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import yaml

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from linalg_rag.config import ComponentConfig  # noqa: E402
from linalg_rag.evaluation.gal_evalset import load_gal_items  # noqa: E402
from linalg_rag.evaluation.gal_harness import load_problem_text  # noqa: E402
from linalg_rag.models.registry import build_component  # noqa: E402
from linalg_rag.protocols import (  # noqa: E402
    ChatMessage,
    GenerationParams,
    LLMResponse,
    ToolSpec,
)
from linalg_rag.safety import assert_not_versioned  # noqa: E402
from linalg_rag.types import ComponentProvenance, Solution, SolutionStep  # noqa: E402

#: The refusal this diagnosis exists for. Another pattern can be named with
#: `--pattern`; the default is the one the author saw.
DEFAULT_PATTERN = "not an object"


def refused_items(lines: Iterable[str], pattern: str) -> list[dict[str, Any]]:
    """The last record of each item whose judge abstained with `pattern`, by item id.

    A checkpoint can hold several lines for one item (a resumed run appends), and
    the one that counts is the last, as the harness reads it. The order is the
    item id's, so `--n` picks the same items every time.
    """
    last: dict[str, dict[str, Any]] = {}
    for line in lines:
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        item_id = (record.get("result") or {}).get("item_id")
        if item_id:
            last[item_id] = record
    chosen = [
        record
        for record in last.values()
        if pattern in ((record.get("result") or {}).get("judge_rationale") or "")
        and record.get("steps")
    ]
    return sorted(chosen, key=lambda r: r["result"]["item_id"])


def solution_of(record: dict[str, Any]) -> Solution:
    """The generator's steps as the checkpoint kept them, in their own order."""
    rows = sorted(record["steps"], key=lambda s: int(s["step_index"]))
    item_id = record["result"]["item_id"]
    return Solution(
        solution_id=record["result"].get("solution_id") or f"probe-{item_id}",
        item_id=item_id,
        steps=tuple(
            SolutionStep(
                step_index=int(row["step_index"]),
                statement=row.get("statement") or "",
                is_final=bool(row.get("is_final")),
            )
            for row in rows
        ),
        provenance=ComponentProvenance(
            component="agent", implementation="checkpoint", config_hash="0" * 64
        ),
    )


class Recording:
    """The judge's backend, with every reply kept. Passes everything else through."""

    def __init__(self, backend: Any) -> None:
        self._backend = backend
        self.replies: list[LLMResponse] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._backend, name)

    def generate(
        self,
        messages: Sequence[ChatMessage],
        params: GenerationParams,
        *,
        tools: Sequence[ToolSpec] | None = None,
    ) -> LLMResponse:
        response: LLMResponse = self._backend.generate(messages, params, tools=tools)
        self.replies.append(response)
        return response


def build_judge(config_path: Path) -> tuple[Recording, Any, dict[str, Any]]:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if "validator_backend" not in raw or "validator" not in raw:
        raise SystemExit(
            f"{config_path} names no validator_backend and validator: the diagnosis "
            "asks the judge only, and will not fall back to the generator's endpoint"
        )
    backend = build_component("llm_backend", ComponentConfig(**raw["validator_backend"]))
    recording = Recording(backend)
    judge = build_component("validator", ComponentConfig(**raw["validator"]), backend=recording)
    return recording, judge, raw


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--pattern", default=DEFAULT_PATTERN)
    parser.add_argument("--items", type=Path, default=_ROOT / "eval_sets/gal/items.yaml")
    parser.add_argument("--content-root", type=Path, default=_ROOT / "eval_sets/gal")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    # The destination before the GPU: the replies quote the problem's own terms.
    stamp = dt.datetime.now().strftime("%Y%m%dT%H%M%S")
    out = assert_not_versioned(args.out / stamp, reason="judge replies about course problems")

    records = refused_items(args.checkpoint.read_text(encoding="utf-8").splitlines(), args.pattern)
    asked = min(args.n, len(records))
    print(f"{len(records)} item rifiutati con «{args.pattern}»; ne rigiudico {asked}")
    records = records[: args.n]
    items = {item.item_id: item for item in load_gal_items(args.items)}

    recording, judge, _ = build_judge(args.config)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for record in records:
        item_id = record["result"]["item_id"]
        solution = solution_of(record)
        problem = load_problem_text(items[item_id], args.content_root)
        before = len(recording.replies)
        report = judge.validate(items[item_id], solution, problem=problem)
        replies = recording.replies[before:]
        row = {
            "item_id": item_id,
            "n_steps": len(solution.steps),
            "rationale_in_the_run": record["result"].get("judge_rationale"),
            "rationale_now": report.rationale,
            "read_now": not (report.rationale or "").startswith("judge abstained"),
            "finish_reason": replies[-1].finish_reason if replies else None,
            "raw_reply": replies[-1].text if replies else None,
        }
        rows.append(row)
        state = "letta" if row["read_now"] else "RIFIUTATA"
        print(f"{item_id}: {state} -- {report.rationale!s:.90}")
    (out / "replies.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    refused = sum(not r["read_now"] for r in rows)
    print(f"rifiutate di nuovo {refused} su {len(rows)}; risposte in {out / 'replies.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
