#!/usr/bin/env python3
"""A run directory rebuilt from its checkpoint after the judge was asked again (D136).

    python scripts/rejudged_run.py results/rq3_gal_final/<run> \\
        results/rq3_gal_final/.checkpoint-<hash>.rejudged.jsonl \\
        --original results/rq3_gal_final/.checkpoint-<hash>.jsonl \\
        --trash ~/.cache/linalg-rag/cestino-rigiudizio

RQ1's downstream reader and RQ3's tables read a run's own files
(`correctness_downstream.json`, `correctness_gal.json` and the GAL CSVs), not
its checkpoint. After `scripts/rejudge.py` those files still carry the old
judge; this writes them again, from the rejudged checkpoint, **with the functions
that wrote them the first time** (`aggregate_correctness`, `summarise_gal`, the
harness's CSV columns), into a new run directory.

**It proves the method before using it.** The same rebuild is first run on the
ORIGINAL checkpoint and compared with the files already on disk; any difference
refuses the whole job, because then the rebuild is not the run's own writer.

**What the new run says about itself.** Its manifest is the old one with a new
`run_id` and `created_at`, and the notes naming the source run, the rejudged
checkpoint and this commit. The `git` block stays the ORIGINAL commit: the
solutions and the CAS verdicts were produced there, and the readers that compare
the commits of the arms they set side by side must keep seeing that. The old
directory is moved to `--trash`, never deleted, so the readers that refuse two
runs of one cell find one.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import shutil
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from linalg_rag.evaluation.aggregation import (  # noqa: E402
    CorrectnessRecord,
    aggregate_correctness,
)
from linalg_rag.evaluation.gal_harness import (  # noqa: E402
    GAL_CLAIM_COLUMNS,
    GAL_RESULT_COLUMNS,
    GAL_STEP_COLUMNS,
    GalClaimRow,
    GalResult,
    GalStepRow,
    summarise_gal,
)
from linalg_rag.manifest import ResultsWriter, load_run_manifest  # noqa: E402

GAL_CSVS = (
    ("results_gal.csv", GAL_RESULT_COLUMNS),
    ("correctness_gal.csv", tuple(CorrectnessRecord.model_fields)),
    ("claims_gal.csv", GAL_CLAIM_COLUMNS),
    ("steps_gal.csv", GAL_STEP_COLUMNS),
)


def _rejudge() -> Any:
    spec = importlib.util.spec_from_file_location("rejudge", _ROOT / "scripts" / "rejudge.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class Scored:
    """A checkpoint read as the harness's four lists, in the run's item order."""

    def __init__(self, checkpoint: Path, order: Sequence[str] | None) -> None:
        payloads = _rejudge().last_lines(checkpoint.read_text(encoding="utf-8").splitlines())
        by_id = {p["result"]["item_id"]: p for p in payloads}
        ids = [i for i in order if i in by_id] if order is not None else list(by_id)
        chosen = [by_id[i] for i in ids]
        self.results = [GalResult.model_validate(p["result"]) for p in chosen]
        self.records = [CorrectnessRecord.model_validate(r) for p in chosen for r in p["records"]]
        self.claims = [GalClaimRow.model_validate(r) for p in chosen for r in p["claims"]]
        self.steps = [GalStepRow.model_validate(r) for p in chosen for r in p["steps"]]


def _report(records: Sequence[CorrectnessRecord]) -> Any:
    return aggregate_correctness(list(records)).as_rows() if records else None


def _csv(rows: Sequence[Any], columns: Sequence[str]) -> list[dict[str, str]]:
    """Rows as `ResultsWriter.write_csv` would write them, read back as strings."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(columns), extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {k: ("" if v is None else v) for k, v in row.model_dump(mode="json").items()}
        )
    return list(csv.DictReader(io.StringIO(buffer.getvalue())))


def rebuild(kind: str, scored: Scored, old: Path) -> dict[str, Any]:
    """The run's own files, recomputed: {filename: JSON payload or CSV rows}."""
    summary_name = "summary_gal.json" if kind == "gal" else "summary_downstream.json"
    old_summary = json.loads((old / summary_name).read_text(encoding="utf-8"))
    summary = summarise_gal(scored.results)
    if kind == "gal":
        files: dict[str, Any] = {
            "summary_gal.json": summary | {"scope": old_summary["scope"]},
            "correctness_gal.json": json.loads(
                (old / "correctness_gal.json").read_text(encoding="utf-8")
            )
            | {"report": _report(scored.records), "reason": None},
        }
        lists: tuple[Sequence[Any], ...] = (
            scored.results,
            scored.records,
            scored.claims,
            scored.steps,
        )
        for (name, columns), rows in zip(GAL_CSVS, lists, strict=True):
            files[name] = _csv(rows, columns)
        return files
    old_correctness = json.loads((old / "correctness_downstream.json").read_text(encoding="utf-8"))
    scope = {k: v for k, v in old_summary.items() if k not in summary}
    return {
        "summary_downstream.json": summary | scope,
        "correctness_downstream.json": old_correctness
        | {"report": _report(scored.records), "reason": None},
    }


def on_disk(files: dict[str, Any], old: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in files:
        text = (old / name).read_text(encoding="utf-8")
        out[name] = (
            list(csv.DictReader(io.StringIO(text))) if name.endswith(".csv") else json.loads(text)
        )
    return out


def same(rebuilt: Any, disk: Any) -> bool:
    """Equal, reading a CSV on the columns the old file has.

    Columns added to the harness after a run (`judge_raw_reply`, the generator's
    tokens) are absent from its CSV; the rebuild writes them empty, and they are
    not a difference in anything the run measured.
    """
    if isinstance(disk, list) and disk and isinstance(disk[0], dict):
        if len(rebuilt) != len(disk):
            return False
        return all({k: r.get(k) for k in d} == d for r, d in zip(rebuilt, disk, strict=True))
    return bool(rebuilt == disk)


def _order(old: Path) -> list[str] | None:
    results = old / "results_gal.csv"
    if not results.is_file():
        return None
    return [row["item_id"] for row in csv.DictReader(results.open(encoding="utf-8"))]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="the run directory to rebuild")
    parser.add_argument("rejudged", type=Path, help="its checkpoint, judged again")
    parser.add_argument("--original", type=Path, required=True, help="the checkpoint it came from")
    parser.add_argument("--trash", type=Path, required=True)
    args = parser.parse_args(argv)

    old = args.run
    kind = "gal" if (old / "correctness_gal.json").is_file() else "downstream"
    if kind == "downstream" and not (old / "correctness_downstream.json").is_file():
        raise SystemExit(f"{old} is neither a GAL run nor a downstream run")
    order = _order(old)

    # The proof: the original checkpoint, rebuilt, must give the files on disk.
    proof = rebuild(kind, Scored(args.original, order), old)
    disk = on_disk(proof, old)
    differing = sorted(name for name in proof if not same(proof[name], disk[name]))
    if differing:
        raise SystemExit(
            f"rebuilding {old.name} from its own checkpoint does not reproduce {differing}: "
            "the rebuild is not the run's writer, and nothing is written"
        )

    files = rebuild(kind, Scored(args.rejudged, order), old)
    manifest = load_run_manifest(old)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=_ROOT, capture_output=True, text=True, check=False
    ).stdout.strip()
    digest = hashlib.sha256(args.rejudged.read_bytes()).hexdigest()
    run_id = hashlib.sha256(f"{manifest.run_id}:{digest}".encode()).hexdigest()[:12]
    new = manifest.model_copy(
        update={
            "run_id": run_id,
            "created_at": datetime.now(UTC).isoformat(),
            "notes": (manifest.notes or "")
            + f"; judge asked again on the replies refused for a malformed `steps` list"
            f" (D136), at commit {commit[:8]}, from run {manifest.run_id} and checkpoint"
            f" {args.rejudged.name} (sha256 {digest[:16]})",
        }
    )
    target = old.parent / run_id
    if target.exists():
        raise SystemExit(f"{target} exists")
    with ResultsWriter(target, new) as writer:
        for name, payload in files.items():
            if name.endswith(".csv"):
                columns = dict(GAL_CSVS)[name]
                writer.write_csv(name, _models(name, files, args.rejudged, order), columns)
            else:
                writer.write_json(name, payload)
        for extra in ("retrieval_context.json", "summary_run.json"):
            if (old / extra).is_file():
                shutil.copy2(old / extra, target / extra)
    args.trash.mkdir(parents=True, exist_ok=True)
    shutil.move(str(old), str(args.trash / f"{old.parent.name}__{old.name}"))
    print(f"{old.name} -> {run_id} ({kind}); il vecchio in {args.trash}")
    return 0


def _models(name: str, files: dict[str, Any], rejudged: Path, order: list[str] | None) -> Any:
    scored = Scored(rejudged, order)
    return {
        "results_gal.csv": scored.results,
        "correctness_gal.csv": scored.records,
        "claims_gal.csv": scored.claims,
        "steps_gal.csv": scored.steps,
    }[name]


if __name__ == "__main__":
    raise SystemExit(main())
