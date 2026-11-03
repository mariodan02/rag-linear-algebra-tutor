"""Reading recorded runs back: which run, which commit, and whether it may be reported.

Synthetic fixtures in both shapes the app reads. The rule under test is the
user-facing one: every screen names its run, and a run started with `--limit` or
`--probe` is shown as not reportable --- read from what the run recorded, never
inferred from its figures.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from linalg_rag.types import VerificationOutcome
from linalg_solver.runs import find_runs, item_count, item_ids, load_item, read_run

CONFIG_HASH = "ab" * 32


def _manifest(path: Path, *, run_id: str, notes: str | None = None, dirty: bool = False) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "run_manifest.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "experiment_id": path.parent.name,
                "created_at": f"2026-09-1{run_id[-1]}T00:00:00",
                "config_hash": CONFIG_HASH,
                "git": {"commit": "0123456789abcdef", "branch": "rq2", "dirty": dirty},
                "notes": notes,
            }
        )
    )


def _csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _gal(root: Path, *, limit: int | None, run_id: str = "run1") -> Path:
    path = root / "rq3_gal_final" / run_id
    _manifest(path, run_id=run_id)
    (path / "summary_run.json").write_text(json.dumps({"item_limit": limit}))
    _csv(
        path / "results_gal.csv",
        [
            {
                "item_id": "gal-1",
                "stratum": "fully_verifiable",
                "topic": "rango",
                "judge_sound": "False",
                "judge_rationale": "step 2 wrong",
                "error": "",
            }
        ],
    )
    _csv(
        path / "steps_gal.csv",
        [
            {
                "item_id": "gal-1",
                "step_index": 0,
                "is_final": "False",
                "statement": "det = -2",
                "n_claims": 2,
                "judge_is_sound": "True",
                "judge_rationale": "ok",
            },
            {
                "item_id": "gal-1",
                "step_index": 1,
                "is_final": "False",
                "statement": "prosa",
                "n_claims": 0,
                "judge_is_sound": "",
                "judge_rationale": "",
            },
            {
                "item_id": "gal-1",
                "step_index": 2,
                "is_final": "True",
                "statement": "rango 1",
                "n_claims": 1,
                "judge_is_sound": "False",
                "judge_rationale": "no",
            },
        ],
    )
    _csv(
        path / "claims_gal.csv",
        [
            {
                "item_id": "gal-1",
                "step_index": 0,
                "claim_id": "c0",
                "kind": "determinant_value",
                "expression": "{}",
                "outcome": "verified",
                "abstention_reason": "",
                "detail": "",
            },
            {
                "item_id": "gal-1",
                "step_index": 0,
                "claim_id": "c1",
                "kind": "equality",
                "expression": "{}",
                "outcome": "abstained",
                "abstention_reason": "undecidable",
                "detail": "",
            },
            {
                "item_id": "gal-1",
                "step_index": 2,
                "claim_id": "c2",
                "kind": "rank",
                "expression": "{}",
                "outcome": "refuted",
                "abstention_reason": "",
                "detail": "the subspace has dimension 2",
            },
        ],
    )
    return path


def _rq2(
    root: Path,
    *,
    probe: bool,
    notes: str | None = None,
    experiment_id: str = "rq2_agentic_verify_regenerate",
    run_id: str = "run2",
) -> Path:
    experiment = root / "rq2_agentic" / experiment_id
    path = experiment / run_id
    _manifest(path, run_id=run_id, notes=notes)
    (path / "summary_rq2.json").write_text(
        json.dumps(
            {
                "probe": probe,
                "reportable": not probe,
                "max_regenerations": 3,
                "max_searches_per_pass": 3,
                "items": 1,
            }
        )
    )
    step = {"item_id": "gal-1", "is_final": True, "statement": "rango 1", "n_claims": 1}
    claim = {
        "item_id": "gal-1",
        "step_index": 0,
        "claim_id": "c",
        "kind": "rank",
        "expression": "{}",
        "abstention_reason": "",
        "detail": "dimension 2",
    }
    record = {
        "item_id": "gal-1",
        "attempts": [
            {"attempt": 0, "rewritten_from": None, "stop_reason": ""},
            {"attempt": 1, "rewritten_from": 0, "stop_reason": "nothing_triggers"},
        ],
        "results": [
            {"stratum": "fully_verifiable", "judge_sound": False},
            {"stratum": "fully_verifiable", "judge_sound": True},
        ],
        "steps": [
            [{**step, "step_index": 0, "judge_is_sound": False}],
            [{**step, "statement": "rango 2", "step_index": 0, "judge_is_sound": True}],
        ],
        "claims": [[{**claim, "outcome": "refuted"}], [{**claim, "outcome": "verified"}]],
        "trajectory": [
            {"notes": [], "queries": ["rango"], "context_chunk_ids": ["x1"]},
            {"notes": ["Il passo 1 e' refutato."], "queries": [], "context_chunk_ids": ["x1"]},
        ],
        "measured": [[], []],
    }
    name = f".checkpoint-{CONFIG_HASH[:16]}.regen3.search3" + (".probe" if probe else "")
    (experiment / f"{name}.jsonl").write_text(json.dumps(record) + "\n")
    return path


class TestWhichRunAndWhetherItMayBeReported:
    def test_a_full_gal_run_is_reportable_and_names_its_commit(self, tmp_path: Path) -> None:
        run = read_run(_gal(tmp_path, limit=None))
        assert run is not None and run.reportable
        assert (run.run_id, run.commit, run.dirty) == ("run1", "0123456789ab", False)

    def test_a_limited_gal_run_is_not(self, tmp_path: Path) -> None:
        run = read_run(_gal(tmp_path, limit=10))
        assert run is not None and not run.reportable
        assert "10 item" in run.not_reportable_because[0]

    def test_a_probe_is_not_and_finds_its_checkpoint(self, tmp_path: Path) -> None:
        run = read_run(_rq2(tmp_path, probe=True))
        assert run is not None and not run.reportable
        assert any("sonda" in r for r in run.not_reportable_because)
        assert run.checkpoint is not None

    def test_a_limited_rq2_run_is_not_either(self, tmp_path: Path) -> None:
        run = read_run(_rq2(tmp_path, probe=False, notes="...; LIMITED RUN, not reportable"))
        assert run is not None and not run.reportable

    def test_a_full_rq2_run_is(self, tmp_path: Path) -> None:
        run = read_run(_rq2(tmp_path, probe=False))
        assert run is not None and run.reportable

    def test_superseded_runs_and_other_shapes_are_left_out(self, tmp_path: Path) -> None:
        _gal(tmp_path, limit=None)
        _gal(tmp_path / "_superseded", limit=None, run_id="run9")
        _manifest(tmp_path / "rq1" / "run3", run_id="run3")
        assert [r.run_id for r in find_runs(tmp_path)] == ["run1"]


class TestOneItem:
    def test_a_gal_item_reads_back_into_step_views(self, tmp_path: Path) -> None:
        run = read_run(_gal(tmp_path, limit=None))
        assert run is not None and item_ids(run) == ["gal-1"]
        item = load_item(run, "gal-1")
        assert item is not None and item.stratum == "fully_verifiable"
        (attempt,) = item.attempts
        steps = attempt.steps
        assert steps[0].outcome is VerificationOutcome.ABSTAINED  # verified + abstained
        assert steps[1].outcome is None and steps[1].judge_is_sound is None
        assert steps[2].outcome is VerificationOutcome.REFUTED
        assert not steps[2].claims[0].detail_withheld_from_model  # no loop, nobody was told
        assert (attempt.sympy.steps_with_claims, attempt.sympy.n_steps) == (2, 3)
        assert (attempt.judge.sound, attempt.judge.unsound, attempt.judge.undecided) == (1, 1, 1)

    def test_an_rq2_item_reads_every_attempt(self, tmp_path: Path) -> None:
        run = read_run(_rq2(tmp_path, probe=True))
        assert run is not None
        item = load_item(run, "gal-1")
        assert item is not None
        first, last = item.attempts
        assert first.steps[0].claims[0].detail_withheld_from_model
        assert last.returned and last.rewritten_from == 1
        assert last.notes == ("Il passo 1 e' refutato.",)
        assert last.judge.overall_is_sound is True

    @pytest.mark.parametrize("probe", [True, False])
    def test_an_unknown_item_is_none(self, tmp_path: Path, probe: bool) -> None:
        run = read_run(_rq2(tmp_path, probe=probe))
        assert run is not None and load_item(run, "nope") is None


@pytest.mark.parametrize("shape", ["gal", "rq2"])
def test_counting_items_matches_listing_them(tmp_path: Path, shape: str) -> None:
    """The listing counts lines instead of decoding them; the count must not move."""
    run = read_run(_gal(tmp_path, limit=None) if shape == "gal" else _rq2(tmp_path, probe=False))
    assert run is not None and item_count(run) == len(item_ids(run)) > 0


class TestTheRejudgedCheckpoint:
    """D136: the judge asked again on unreadable replies; the thesis reads that file."""

    def test_an_rq2_run_reads_its_rejudged_sibling(self, tmp_path: Path) -> None:
        path = _rq2(tmp_path, probe=False)
        original = path.parent / f".checkpoint-{CONFIG_HASH[:16]}.regen3.search3.jsonl"
        record = json.loads(original.read_text())
        record["results"][-1]["judge_sound"] = None  # the original: the judge's reply unreadable
        original.write_text(json.dumps(record) + "\n")
        record["results"][-1]["judge_sound"] = True
        rejudged = path.parent / f".checkpoint-{CONFIG_HASH[:16]}.rejudged.regen3.search3.jsonl"
        rejudged.write_text(json.dumps(record) + "\n")
        run = read_run(path)
        assert run is not None and run.rejudged and run.checkpoint == rejudged
        item = load_item(run, "gal-1")
        assert item is not None and item.attempts[-1].judge.overall_is_sound is True

    def test_without_one_the_original(self, tmp_path: Path) -> None:
        run = read_run(_rq2(tmp_path, probe=False))
        assert run is not None and not run.rejudged and run.checkpoint is not None


def test_the_open_model_loop_is_offered_and_its_probe_is_not(tmp_path: Path) -> None:
    """D138's loops: RQ2's shape, under `rq2_open_`; their probes stay out of every list."""
    from fastapi.testclient import TestClient

    from linalg_solver.api import Library, create_app

    _rq2(tmp_path, probe=False, experiment_id="rq2_open_qwen3_loop", run_id="run2")
    _rq2(tmp_path, probe=True, experiment_id="rq2_open_qwen3_loop", run_id="run1")
    library = Library(root=Path(__file__).resolve().parents[2], results=tmp_path, environ={})
    client = TestClient(create_app(library, static=None))
    offered = [s["key"] for s in client.get("/api/solutions").json()]
    assert offered == ["rq2_agentic~rq2_open_qwen3_loop~run2"]
    listed = [r["run_id"] for r in client.get("/api/runs?all=true").json()]
    assert listed == ["run2"]


def test_a_gal_run_reads_its_rejudged_checkpoint_when_there_is_one(tmp_path: Path) -> None:
    """RQ5's runs without retrieval: the CSVs carry the judge before D136, the checkpoint after."""
    path = _gal(tmp_path, limit=None)
    entry = {
        "result": {
            "item_id": "gal-1",
            "stratum": "fully_verifiable",
            "topic": "rango",
            "judge_sound": True,
            "judge_rationale": "asked again",
            "error": None,
        },
        "records": [],
        "steps": [
            {
                "item_id": "gal-1",
                "step_index": 0,
                "is_final": True,
                "statement": "det = -2",
                "n_claims": 0,
                "judge_is_sound": True,
                "judge_rationale": "ok",
            }
        ],
        "claims": [],
    }
    rejudged = path.parent / f".checkpoint-{CONFIG_HASH[:16]}.rejudged.jsonl"
    rejudged.write_text(json.dumps(entry) + "\n")
    run = read_run(path)
    assert run is not None and run.shape == "gal" and run.rejudged and run.checkpoint == rejudged
    item = load_item(run, "gal-1")
    assert (
        item is not None and item.attempts[0].judge.overall_is_sound is True
    )  # the CSV said False
    assert item_ids(run) == ["gal-1"] and item_count(run) == 1


def test_a_limited_gal_run_never_borrows_the_full_runs_checkpoint(tmp_path: Path) -> None:
    """The checkpoint is per config, so a --limit run of it shares the name: it keeps its CSVs."""
    path = _gal(tmp_path, limit=10)
    (path.parent / f".checkpoint-{CONFIG_HASH[:16]}.rejudged.jsonl").write_text("{}\n")
    run = read_run(path)
    assert run is not None and run.checkpoint is None and not run.rejudged
