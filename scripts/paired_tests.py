#!/usr/bin/env python3
"""The paired reading of RQ2's and RQ4's verdict cells: an exact McNemar test.

    python scripts/paired_tests.py [--results results] [--out results]

**Beside the verdicts, never in their place.** D115 and D121 fixed an UNPAIRED
criterion before the runs --- two binomial proportions, two combined standard
errors --- so that RQ2 and RQ4 read like RQ1's downstream half. The arms scored
the same items, and chapters 8 and 9 name the unpaired test as a threat: a paired
test uses what the design gives and is more powerful. This computes it, on the
same cell (the validator, the fully-verifiable stratum), on the items both arms
decided, from the checkpoints the two reports read and with their own readers,
so the counts cannot disagree with the verdicts'.

**The test.** For two arms, `b` items are sound only in the first and `c` only in
the second; the items sound or unsound in both carry no information about the
difference. Under the null hypothesis each discordant item is equally likely to
fall either way, so the two-sided exact p-value is the binomial tail of
`min(b, c)` in `b + c` trials at 1/2, doubled and capped at 1. No correction for
multiple comparisons is applied here; the chapters say how many are read.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))


def _script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, _ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for ``b`` and ``c`` discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n
    return float(min(1.0, 2 * tail))


def paired(rq4: Any, a: Sequence[Any], b: Sequence[Any]) -> dict[str, Any]:
    """Discordant counts and the exact p-value, on the reports' own cell."""
    only_a, only_b = rq4.discordant(a, b)
    return {"only_first": only_a, "only_second": only_b, "p": mcnemar_exact(only_a, only_b)}


def rq4_rows(rq4: Any, results: Path) -> list[dict[str, Any]]:
    loaded, _, _ = rq4.load_arms(results)
    common = sorted(set.intersection(*(set(items) for items in loaded.values())))
    arm = {name: [items[i] for i in common] for name, items in loaded.items()}
    rows = [{"question": "rq4", "first": rq4.BOOK_ORDER, "second": rq4.RAG}]
    rows[0] |= paired(rq4, arm[rq4.BOOK_ORDER], arm[rq4.RAG])
    for position in rq4.POSITIONS[1:]:
        name = f"long_context/{position}"
        rows.append(
            {"question": "rq4", "first": name, "second": rq4.BOOK_ORDER}
            | paired(rq4, arm[name], arm[rq4.BOOK_ORDER])
        )
    return rows


def rq2_rows(rq2: Any, rq4: Any, results: Path) -> list[dict[str, Any]]:
    loaded = rq2.load(results, probes=False)
    common = rq2.common_items(loaded)
    shared = {name: [arm.items[i] for i in common] for name, arm in loaded.items()}
    return [
        {"question": "rq2", "first": first, "second": second}
        | paired(rq4, shared[first], shared[second])
        for first, second, _ in rq2.COMPARISONS
    ]


def write_run(out_root: Path, rows: Sequence[dict[str, Any]]) -> Path:
    """A manifested run holding the rows; refused from a dirty tree."""
    import datetime as dt
    import hashlib

    from linalg_rag.manifest import (
        ResultsWriter,
        RunManifest,
        capture_environment,
        capture_git_state,
    )
    from linalg_rag.seeding import SeedState

    git = capture_git_state()
    if git.dirty:
        raise SystemExit("refusing to write from a dirty tree: the run could not be re-derived")
    payload = json.dumps(list(rows), sort_keys=True)
    manifest = RunManifest(
        run_id=hashlib.sha256(payload.encode()).hexdigest()[:12],
        created_at=dt.datetime.now(dt.UTC).isoformat(),
        experiment_id="paired_tests",
        research_question="rq2+rq4",
        config_hash=hashlib.sha256(b"paired_tests").hexdigest(),
        git=git,
        seeds=SeedState(seed=0, caveats=("deterministic: counts over checkpoints",)),
        environment=capture_environment(),
        notes="exact McNemar beside the D115 and D121 verdicts, never in their place",
    )
    run_dir = out_root / "paired_tests" / manifest.run_id
    with ResultsWriter(run_dir, manifest) as writer:
        writer.write_json("paired_tests.json", list(rows))
    return run_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=_ROOT / "results")
    parser.add_argument("--out", type=Path, default=None, help="write a manifested run here")
    args = parser.parse_args(argv)

    rq4 = _script("rq4_report")
    rq2 = _script("rq2_report")
    rows = rq2_rows(rq2, rq4, args.results) + rq4_rows(rq4, args.results)
    for row in rows:
        print(
            f"{row['question']}: {row['first']} contro {row['second']}: "
            f"solo il primo {row['only_first']}, solo il secondo {row['only_second']}, "
            f"McNemar esatto p = {row['p']:.3f}"
        )
    if args.out is not None:
        print(f"wrote {write_run(args.out, rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
