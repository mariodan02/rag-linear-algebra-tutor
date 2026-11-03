"""Recorded runs, read back into the same step views the solver shows.

Four shapes exist under `results/`, and each is read as the code that wrote
it left it:

- **a GAL run** (RQ3, RQ5, RQ1 downstream): `results_gal.csv`, `steps_gal.csv`,
  `claims_gal.csv`, one solution per item, and `summary_run.json` carrying the
  `item_limit` the run was started with;
- **an RQ2 run**: `summary_rq2.json` beside the manifest, and the per-item
  checkpoint (D64) in the experiment's directory, holding every attempt. Its
  name is derived as `scripts/rq2_agentic.py::checkpoint_path` derives it, and
  its D136 re-judged sibling is read where it exists;
- **a downstream run** (`scripts/rq1_downstream.py`: RQ1's downstream half, RQ5
  with retrieval, RQ2's fixed-pipeline controls): the manifest, and one solution
  per item in the experiment's checkpoint beside it. Its name is derived from
  the run's cell (budget, `k`, context ceiling, query) as that script derives it,
  never globbed; where the D136 re-judged sibling exists it is the one read,
  since the thesis's figures come from it;
- **a long-context run** (`scripts/rq4_long_context.py`, RQ4): the same records,
  in a checkpoint named after the ordering of the books, read as a downstream
  run whose cell is that ordering.

Runs can live in more than one root: `results/` and the roots the app's config
names under `extras.webapp.extra_results_roots`. The same run reached through
two roots is listed once, from the first.

**Every screen names its run**: id, experiment, commit and whether the tree was
clean, from `run_manifest.json`. A run started with `--limit` or `--probe` is
**not reportable**, and says so; a dirty tree is a second, separate warning ---
the figures cannot be re-derived from a commit. Neither is decided here beyond
reading what the run itself recorded.
"""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from linalg_rag.types import FrozenModel, VerificationOutcome, worst_outcome
from linalg_solver.views import (
    ClaimView,
    JudgeSummary,
    StepView,
    SympySummary,
    sympy_summary,
)

__all__ = [
    "ItemAttempt",
    "ItemRecord",
    "RunInfo",
    "find_runs",
    "item_count",
    "item_ids",
    "latest",
    "load_item",
    "read_run",
]

_GAL_FILES = ("results_gal.csv", "steps_gal.csv", "claims_gal.csv")
#: `scripts/rq1_downstream.py`'s context ceiling before `--context-characters`.
_DOWNSTREAM_DEFAULT_CONTEXT = 8000
_SKIPPED = ("_superseded", "_conservati")


class RunInfo(FrozenModel):
    path: Path
    shape: Literal["gal", "rq2", "downstream"]
    experiment_id: str
    run_id: str
    commit: str
    branch: str | None = None
    dirty: bool
    created_at: str | None = None
    notes: str | None = None
    item_limit: int | None = None
    probe: bool = False
    #: RQ2 and downstream: where the per-item records are, if the file is here.
    checkpoint: Path | None = None
    #: Downstream: the cell the run solved under, as its checkpoint's name spells
    #: it (`size2048.k20.ctx28000.qreformulated`). Two cells are two conditions.
    cell: str | None = None
    #: The checkpoint read is the D136 re-judged one.
    rejudged: bool = False
    #: The generator's model, as the run's own config snapshot names it; `None`
    #: when the manifest records no snapshot. Read, never inferred from a name.
    model: str | None = None

    @property
    def not_reportable_because(self) -> tuple[str, ...]:
        reasons = []
        if self.probe:
            reasons.append("è una sonda (--probe)")
        if self.item_limit is not None:
            reasons.append(f"ha girato su {self.item_limit} item soltanto (--limit)")
        return tuple(reasons)

    @property
    def reportable(self) -> bool:
        return not self.not_reportable_because


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _generator_model(manifest: dict[str, Any]) -> str | None:
    backend = (manifest.get("config_snapshot") or {}).get("llm_backend") or {}
    model = (backend.get("params") or {}).get("model_id")
    return str(model) if model else None


def latest(runs: Iterable[RunInfo]) -> list[RunInfo]:
    """The newest reportable run of each (model, experiment), newest first.

    What a reader wants from `results/`: one run per model and experiment, the
    one that counts. Probes, `--limit` runs and runs a later one superseded are
    left out here, not deleted: `find_runs` still lists them all.
    """
    kept: dict[tuple[str | None, str, str | None], RunInfo] = {}
    for run in runs:
        if not run.reportable:
            continue
        key = (run.model, run.experiment_id, run.cell)
        if key not in kept or (run.created_at or "") > (kept[key].created_at or ""):
            kept[key] = run
    return sorted(kept.values(), key=lambda r: r.created_at or "", reverse=True)


def read_run(path: Path) -> RunInfo | None:
    """A run directory, or `None` when it is neither shape the app reads."""
    manifest_path = path / "run_manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = _json(manifest_path)
    git = manifest.get("git") or {}
    common: dict[str, Any] = {
        "path": path,
        "experiment_id": manifest.get("experiment_id", ""),
        "run_id": manifest.get("run_id", path.name),
        "commit": str(git.get("commit", ""))[:12],
        "branch": git.get("branch"),
        "dirty": bool(git.get("dirty", False)),
        "created_at": manifest.get("created_at"),
        "notes": manifest.get("notes"),
        "model": _generator_model(manifest),
    }
    if (path / "summary_rq2.json").is_file():
        summary = _json(path / "summary_rq2.json")
        probe = bool(summary.get("probe", False)) or summary.get("reportable") is False
        # The RQ2 runner records a plain `--limit` only in the manifest's note.
        limited = probe or "LIMITED RUN" in str(manifest.get("notes") or "")
        prefix = f".checkpoint-{str(manifest.get('config_hash', ''))[:16]}"
        rest = (
            f"regen{summary.get('max_regenerations')}"
            f".search{summary.get('max_searches_per_pass')}"
            + (".probe" if summary.get("probe") else "")
            + ".jsonl"
        )
        # The D136 re-judged sibling, when there is one: the thesis's figures come from it.
        rejudged, plain = (
            path.parent / f"{prefix}.rejudged.{rest}",
            path.parent / f"{prefix}.{rest}",
        )
        checkpoint = rejudged if rejudged.is_file() else plain if plain.is_file() else None
        return RunInfo(
            shape="rq2",
            probe=probe,
            item_limit=summary.get("items") if limited else None,
            checkpoint=checkpoint,
            rejudged=checkpoint == rejudged,
            **common,
        )
    if all((path / name).is_file() for name in _GAL_FILES):
        summary_path = path / "summary_run.json"
        limit = _json(summary_path).get("item_limit") if summary_path.is_file() else None
        # The D136 re-judged checkpoint beside the run, when there is one: same rows
        # as the CSVs, the judge asked again where its reply was unreadable. The
        # thesis's figures come from it, so the page does too.
        rejudged = (
            path.parent / f".checkpoint-{str(manifest.get('config_hash', ''))[:16]}.rejudged.jsonl"
        )
        if limit is None and rejudged.is_file():
            return RunInfo(shape="gal", checkpoint=rejudged, rejudged=True, **common)
        return RunInfo(shape="gal", item_limit=limit, **common)
    if (path / "summary_long_context.json").is_file():
        return _read_long_context(path, manifest, common)
    return _read_downstream(path, manifest, common)


def _read_long_context(
    path: Path, manifest: Mapping[str, Any], common: dict[str, Any]
) -> RunInfo | None:
    """An RQ4 run (`scripts/rq4_long_context.py`): one ordering of the books in the context.

    Its checkpoint holds one solution per item in the downstream record's shape,
    named after the ordering, so it is read as a downstream run whose cell is the
    ordering. The moved orderings score only the judged items (D55): that is the
    design, not a `--limit`.
    """
    position = _json(path / "summary_long_context.json").get("position")
    config_hash = str(manifest.get("config_hash") or "")
    if not position or not config_hash:
        return None
    prefix = f".checkpoint-{config_hash[:16]}"
    rejudged = path.parent / f"{prefix}.rejudged.{position}.jsonl"
    plain = path.parent / f"{prefix}.{position}.jsonl"
    checkpoint = rejudged if rejudged.is_file() else plain if plain.is_file() else None
    if checkpoint is None:
        return None
    return RunInfo(
        shape="downstream",
        checkpoint=checkpoint,
        cell=f"long context, {position}",
        rejudged=checkpoint == rejudged,
        **common,
    )


def _downstream_cell(path: Path, manifest: Mapping[str, Any]) -> dict[str, Any] | None:
    """Budget, `k`, context ceiling and query of a downstream run, as it recorded them.

    `summary_downstream.json` carries all four; a run that wrote none (RQ2's
    control) has the first three in its manifest's note, which the script fills
    from its arguments, and the query in `retrieval_context.json`. The note's
    "query statement" is a fixed phrase in the script, never the query used, so
    it is not read. Absent all of these, the cell is unknown and the run is not
    read: guessing it could open another condition's checkpoint.
    """
    summary_path = path / "summary_downstream.json"
    summary = _json(summary_path) if summary_path.is_file() else {}
    note = str(manifest.get("notes") or "")
    found = re.search(r"budget (\d+); k (\d+)(?:; context ceiling (\d+) characters)?", note)
    size = summary.get("size") or (int(found.group(1)) if found else None)
    k = summary.get("k") or (int(found.group(2)) if found else None)
    context = summary.get("context_characters") or (
        int(found.group(3)) if found and found.group(3) else _DOWNSTREAM_DEFAULT_CONTEXT
    )
    query = summary.get("query_formulation")
    if query is None and (path / "retrieval_context.json").is_file():
        sources = {str(e.get("query_source")) for e in _json(path / "retrieval_context.json")}
        query = sources.pop() if len(sources) == 1 else None
    if query in (None, "None") and summary:
        query = "statement"  # written before the field existed (D100): the statement
    if size is None or k is None or query in (None, "None"):
        return None
    return {"size": int(size), "k": int(k), "context": int(context), "query": str(query)}


def downstream_checkpoint_names(config_hash: str, cell: Mapping[str, Any]) -> list[str]:
    """The names `scripts/rq1_downstream.py::checkpoint_path` gave this cell, newest first.

    The name gained the context ceiling on 2026-09-11 (D95) and the query on
    2026-09-13 (D100); a run from before either carries the shorter name, and only
    for the values those versions could run (ceiling 8,000, the statement).
    """
    prefix = f".checkpoint-{config_hash[:16]}"
    size, k, context, query = cell["size"], cell["k"], cell["context"], cell["query"]
    names = [f"size{size}.k{k}.ctx{context}.q{query}"]
    if query == "statement":
        names.append(f"size{size}.k{k}.ctx{context}")
        if context == _DOWNSTREAM_DEFAULT_CONTEXT:
            names.append(f"size{size}.k{k}")
    return [f"{prefix}.{name}.jsonl" for name in names]


def _read_downstream(
    path: Path, manifest: Mapping[str, Any], common: dict[str, Any]
) -> RunInfo | None:
    cell = _downstream_cell(path, manifest)
    config_hash = str(manifest.get("config_hash") or "")
    if cell is None or not config_hash:
        return None
    for name in downstream_checkpoint_names(config_hash, cell):
        prefix, rest = name.split(".", 2)[1], name.split(".", 2)[2]
        rejudged = path.parent / f".{prefix}.rejudged.{rest}"
        plain = path.parent / name
        checkpoint = rejudged if rejudged.is_file() else plain if plain.is_file() else None
        if checkpoint is None:
            continue
        note = str(manifest.get("notes") or "")
        limited = re.search(r"(\d+) items; LIMITED RUN", note)
        return RunInfo(
            shape="downstream",
            checkpoint=checkpoint,
            cell=name[len(f".{prefix}.") : -len(".jsonl")],
            rejudged=checkpoint == rejudged,
            item_limit=int(limited.group(1)) if limited else None,
            **common,
        )
    return None


def find_runs(results_root: Path) -> list[RunInfo]:
    """Every readable run under `results_root`, newest first; superseded ones left out."""
    runs = []
    for manifest in results_root.rglob("run_manifest.json"):
        if any(part in _SKIPPED for part in manifest.relative_to(results_root).parts):
            continue
        try:
            info = read_run(manifest.parent)
        except (OSError, ValueError):  # unreadable or half-copied: not a run to show
            continue
        if info is not None:
            runs.append(info)
    return sorted(runs, key=lambda r: r.created_at or "", reverse=True)


# ---------------------------------------------------------------------------
# One item
# ---------------------------------------------------------------------------


class ItemAttempt(FrozenModel):
    index: int
    returned: bool
    steps: tuple[StepView, ...]
    sympy: SympySummary
    judge: JudgeSummary
    rewritten_from: int | None = None
    reformalised: tuple[int, ...] = ()
    queries: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    context_chunk_ids: tuple[str, ...] = ()
    stop_reason: str = ""
    error: str | None = None


class ItemRecord(FrozenModel):
    item_id: str
    #: Curated for every GAL item (D49), read from the result row.
    stratum: str
    topic: str = ""
    attempts: tuple[ItemAttempt, ...]


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _tri(value: Any) -> bool | None:
    """A judge verdict as written to CSV or JSON; blank is undecided, never False."""
    if isinstance(value, bool) or value is None:
        return value
    return {"True": True, "False": False, "true": True, "false": False}.get(str(value))


def _as_int(value: Any) -> int:
    return int(value)


def _as_bool(value: Any) -> bool:
    return value is True or str(value) == "True"


def _steps(
    step_rows: Iterable[Mapping[str, Any]],
    claim_rows: Iterable[Mapping[str, Any]],
    *,
    in_loop: bool,
    measured: Sequence[int] = (),
) -> tuple[StepView, ...]:
    """Step views from recorded rows: the step's sentence, its claims, the judge's verdict."""
    claims_by_step: dict[int, list[ClaimView]] = {}
    for row in claim_rows:
        outcome = VerificationOutcome(row["outcome"]) if row.get("outcome") else None
        index = _as_int(row["step_index"])
        claims_by_step.setdefault(index, []).append(
            ClaimView(
                claim_id=str(row["claim_id"]),
                kind=str(row.get("kind") or ""),
                expression=str(row.get("expression") or ""),
                outcome=outcome or VerificationOutcome.ERROR,
                abstention_reason=str(row.get("abstention_reason") or ""),
                detail=str(row.get("detail") or ""),
                detail_withheld_from_model=(
                    in_loop and index not in measured and outcome is VerificationOutcome.REFUTED
                ),
            )
        )
    views = []
    for row in step_rows:
        index = _as_int(row["step_index"])
        claims = tuple(claims_by_step.get(index, ()))
        views.append(
            StepView(
                step_index=index,
                statement=str(row.get("statement") or ""),
                is_final=_as_bool(row.get("is_final")),
                claims=claims,
                outcome=worst_outcome([c.outcome for c in claims]),
                measured_after=index in measured,
                judged=True,
                judge_is_sound=_tri(row.get("judge_is_sound")),
                judge_rationale=str(row.get("judge_rationale") or ""),
            )
        )
    return tuple(sorted(views, key=lambda v: v.step_index))


def _judge(steps: Sequence[StepView], result: Mapping[str, Any]) -> JudgeSummary:
    """The judge's line from a result row and the step rows it judged."""
    return JudgeSummary(
        judged=True,
        overall_is_sound=_tri(result.get("judge_sound")),
        n_steps=len(steps),
        sound=sum(1 for s in steps if s.judge_is_sound is True),
        unsound=sum(1 for s in steps if s.judge_is_sound is False),
        undecided=sum(1 for s in steps if s.judge_is_sound is None),
        rationale=str(result.get("judge_rationale") or ""),
    )


def _attempt(
    index: int,
    returned: bool,
    result: Mapping[str, Any],
    steps: tuple[StepView, ...],
    **extra: Any,
) -> ItemAttempt:
    return ItemAttempt(
        index=index,
        returned=returned,
        steps=steps,
        sympy=sympy_summary(steps),
        judge=_judge(steps, result),
        error=str(result.get("error")) if result.get("error") else None,
        **extra,
    )


def _item_of(entry: Mapping[str, Any]) -> str:
    """The item a checkpoint line is about: at the top (RQ2) or in its result (downstream)."""
    return str(entry["item_id"] if "item_id" in entry else entry["result"]["item_id"])


def _entries(checkpoint: Path) -> Iterable[dict[str, Any]]:
    with checkpoint.open(encoding="utf-8") as handle:
        yield from (json.loads(line) for line in handle if line.strip())


def item_ids(run: RunInfo) -> list[str]:
    if run.shape == "gal" and run.checkpoint is None:
        return [row["item_id"] for row in _rows(run.path / "results_gal.csv")]
    if run.checkpoint is None:
        return []
    return [_item_of(entry) for entry in _entries(run.checkpoint)]


def item_count(run: RunInfo) -> int:
    """How many items the run holds, without decoding them.

    A checkpoint has one item per non-blank line (D64), so counting lines gives
    `len(item_ids(run))` without parsing megabytes of JSON on every listing.
    The GAL results file is parsed as CSV, since a rationale can span lines.
    """
    if run.shape == "gal" and run.checkpoint is None:
        return len(_rows(run.path / "results_gal.csv"))
    if run.checkpoint is None:
        return 0
    with run.checkpoint.open("rb") as handle:
        return sum(1 for line in handle if line.strip())


def load_item(run: RunInfo, item_id: str) -> ItemRecord | None:
    if run.shape == "gal" and run.checkpoint is None:
        return _load_gal(run, item_id)
    if run.shape in ("gal", "downstream"):  # one solution per item, as the GAL harness writes it
        return _load_downstream(run, item_id)
    return _load_rq2(run, item_id)


def _load_downstream(run: RunInfo, item_id: str) -> ItemRecord | None:
    """One solution per item, recorded as the GAL harness writes its rows."""
    if run.checkpoint is None:
        return None
    entry = next((e for e in _entries(run.checkpoint) if _item_of(e) == item_id), None)
    if entry is None:
        return None
    result = entry["result"]
    steps = _steps(entry.get("steps") or [], entry.get("claims") or [], in_loop=False)
    return ItemRecord(
        item_id=item_id,
        stratum=str(result.get("stratum", "")),
        topic=str(result.get("topic", "")),
        attempts=(_attempt(0, True, result, steps),),
    )


def _load_gal(run: RunInfo, item_id: str) -> ItemRecord | None:
    result = next((r for r in _rows(run.path / "results_gal.csv") if r["item_id"] == item_id), None)
    if result is None:
        return None
    steps = _steps(
        [r for r in _rows(run.path / "steps_gal.csv") if r["item_id"] == item_id],
        [r for r in _rows(run.path / "claims_gal.csv") if r["item_id"] == item_id],
        in_loop=False,
    )
    return ItemRecord(
        item_id=item_id,
        stratum=result["stratum"],
        topic=result.get("topic", ""),
        attempts=(_attempt(0, True, result, steps),),
    )


def _load_rq2(run: RunInfo, item_id: str) -> ItemRecord | None:
    if run.checkpoint is None:
        return None
    record = next((e for e in _entries(run.checkpoint) if _item_of(e) == item_id), None)
    if record is None:
        return None
    n = len(record["results"])
    measured = record.get("measured") or [[] for _ in range(n)]
    attempts = []
    for i in range(n):
        row = record["attempts"][i] if i < len(record["attempts"]) else {}
        trajectory = record["trajectory"][i] if i < len(record["trajectory"]) else {}
        steps = _steps(record["steps"][i], record["claims"][i], in_loop=True, measured=measured[i])
        attempts.append(
            _attempt(
                i,
                i == n - 1,
                record["results"][i],
                steps,
                rewritten_from=(
                    row["rewritten_from"] + 1 if row.get("rewritten_from") is not None else None
                ),
                reformalised=tuple(s + 1 for s in trajectory.get("reformalised_steps", ())),
                queries=tuple(trajectory.get("queries", ())),
                notes=tuple(trajectory.get("notes", ())),
                context_chunk_ids=tuple(trajectory.get("context_chunk_ids", ())),
                stop_reason=str(row.get("stop_reason") or ""),
            )
        )
    first = record["results"][0] if n else {}
    return ItemRecord(
        item_id=item_id,
        stratum=str(first.get("stratum", "")),
        topic=str(first.get("topic", "")),
        attempts=tuple(attempts),
    )
