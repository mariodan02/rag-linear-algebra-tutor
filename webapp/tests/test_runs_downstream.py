"""Downstream runs: one solution per item, in the experiment's checkpoint beside the run.

`scripts/rq1_downstream.py` writes them for RQ1's downstream half, RQ5 with
retrieval and RQ2's fixed-pipeline controls. Synthetic fixtures only: the real
checkpoints are not read here. What is under test is that the checkpoint is the
one the run's own cell names --- never another condition's --- that the D136
re-judged sibling wins, and that two cells stay two runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from linalg_solver.api import Library, create_app, extra_results_roots
from linalg_solver.runs import find_runs, item_count, item_ids, latest, load_item, read_run

REPO = Path(__file__).resolve().parents[2]
HASH = "cd" * 32
CELL = "size2048.k20.ctx28000.qreformulated"
LLAMA = "meta-llama/Llama-3.3-70B-Instruct"


def _entry(item: str, *, sound: str | None, rationale: str = "fine") -> dict[str, Any]:
    return {
        "result": {
            "item_id": item,
            "stratum": "fully_verifiable",
            "topic": "rango",
            "judge_sound": sound,
            "judge_rationale": rationale,
            "error": None,
        },
        "records": [],
        "steps": [
            {
                "item_id": item,
                "step_index": 0,
                "is_final": False,
                "statement": "det(A) = -2",
                "n_claims": 1,
                "judge_is_sound": sound,
                "judge_rationale": rationale,
            },
            {
                "item_id": item,
                "step_index": 1,
                "is_final": True,
                "statement": "rank(A) = 2",
                "n_claims": 0,
                "judge_is_sound": sound,
                "judge_rationale": rationale,
            },
        ],
        "claims": [
            {
                "item_id": item,
                "step_index": 0,
                "is_final": False,
                "claim_id": f"{item}-c0",
                "kind": "determinant_value",
                "expression": "{}",
                "statement": "det(A) = -2",
                "outcome": "refuted",
                "abstention_reason": "",
                "detail": "det is 2",
            },
        ],
    }


def _downstream(
    root: Path,
    experiment: str,
    run_id: str,
    *,
    created: str = "2026-09-20T00:00:00",
    summary: dict[str, Any] | None = None,
    notes: str = "RQ1 downstream half; budget 2048; k 20; context ceiling 28000 characters; "
    "query statement (D79); 2 items",
    context_query: str | None = None,
    checkpoints: dict[str, list[dict[str, Any]]] | None = None,
    model: str = LLAMA,
) -> Path:
    run = root / "rq1_downstream" / experiment / run_id
    run.mkdir(parents=True, exist_ok=True)
    (run / "run_manifest.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "experiment_id": experiment,
                "created_at": created,
                "config_hash": HASH,
                "git": {"commit": "fedcba9876543210", "branch": "stable", "dirty": False},
                "notes": notes,
                "config_snapshot": {"llm_backend": {"params": {"model_id": model}}},
            }
        )
    )
    if summary is not None:
        (run / "summary_downstream.json").write_text(json.dumps(summary))
    if context_query is not None:
        (run / "retrieval_context.json").write_text(
            json.dumps([{"item_id": "gal-1", "query_source": context_query}])
        )
    for name, entries in (checkpoints or {}).items():
        (run.parent / name).write_text("".join(json.dumps(e) + "\n" for e in entries))
    return run


#: The note a run from before the ceiling flag wrote: 8,000, the script's default.
OLD_NOTE = (
    "RQ1 downstream half; budget {}; k {}; context ceiling 8000 characters; query statement (D79)"
)

SUMMARY = {"size": 2048, "k": 20, "context_characters": 28000, "query_formulation": "reformulated"}
PLAIN = f".checkpoint-{HASH[:16]}.{CELL}.jsonl"
REJUDGED = f".checkpoint-{HASH[:16]}.rejudged.{CELL}.jsonl"


class TestWhichCheckpoint:
    def test_the_rejudged_one_wins_and_names_its_cell(self, tmp_path: Path) -> None:
        path = _downstream(
            tmp_path,
            "rq5_small_open_retrieval",
            "r1",
            summary=SUMMARY,
            checkpoints={
                PLAIN: [_entry("gal-1", sound=None, rationale="judge abstained: x")],
                REJUDGED: [_entry("gal-1", sound="True")],
            },
        )
        run = read_run(path)
        assert run is not None and run.shape == "downstream"
        assert run.rejudged and run.checkpoint is not None and run.checkpoint.name == REJUDGED
        assert run.cell == CELL and run.model == LLAMA and run.reportable
        item = load_item(run, "gal-1")
        assert item is not None and item.attempts[0].judge.overall_is_sound is True

    def test_without_a_rejudged_one_the_checkpoint_itself(self, tmp_path: Path) -> None:
        path = _downstream(
            tmp_path,
            "rq5_qwen3_retrieval",
            "r1",
            summary=SUMMARY,
            checkpoints={PLAIN: [_entry("gal-1", sound="False")]},
        )
        run = read_run(path)
        assert run is not None and not run.rejudged and run.checkpoint is not None
        assert run.checkpoint.name == PLAIN

    def test_another_cells_checkpoint_is_never_opened(self, tmp_path: Path) -> None:
        """Only k=5 is on disk; the run solved at k=20, so there is nothing of its own to read."""
        other = f".checkpoint-{HASH[:16]}.size2048.k5.ctx28000.qreformulated.jsonl"
        path = _downstream(
            tmp_path,
            "rq5_qwen3_retrieval",
            "r1",
            summary=SUMMARY,
            checkpoints={other: [_entry("gal-1", sound="True")]},
        )
        assert read_run(path) is None

    def test_a_run_without_its_summary_reads_its_cell_from_note_and_context(
        self, tmp_path: Path
    ) -> None:
        """RQ2's control wrote no summary: the note gives the cell, the context the query.

        The note's "query statement" is a fixed phrase in the script, not the query.
        """
        path = _downstream(
            tmp_path,
            "rq2_fixed_pipeline_control",
            "r1",
            context_query="reformulated",
            checkpoints={REJUDGED: [_entry("gal-1", sound="True")]},
        )
        run = read_run(path)
        assert run is not None and run.cell == CELL and run.rejudged

    def test_a_run_whose_query_is_unknown_is_not_read(self, tmp_path: Path) -> None:
        path = _downstream(
            tmp_path,
            "rq5_qwen3_retrieval",
            "r1",
            checkpoints={REJUDGED: [_entry("gal-1", sound="True")]},
        )
        assert read_run(path) is None

    def test_a_run_from_before_the_name_carried_ceiling_and_query(self, tmp_path: Path) -> None:
        """Before 2026-09-11 the name was `.size{s}.k{k}`, at the 8,000 ceiling only."""
        legacy = f".checkpoint-{HASH[:16]}.size1024.k5.jsonl"
        path = _downstream(
            tmp_path,
            "rq1_downstream_baseline_fixed",
            "r1",
            summary={"size": 1024, "k": 5},
            notes=OLD_NOTE.format(1024, 5),
            checkpoints={legacy: [_entry("gal-1", sound="True")]},
        )
        run = read_run(path)
        assert run is not None and run.cell == "size1024.k5"

    def test_a_limited_run_is_not_reportable(self, tmp_path: Path) -> None:
        path = _downstream(
            tmp_path,
            "rq5_qwen3_retrieval",
            "r1",
            summary=SUMMARY,
            notes="RQ1 downstream half; budget 2048; k 20; context ceiling 28000 characters; "
            "query statement (D79); 5 items; LIMITED RUN, not reportable",
            checkpoints={PLAIN: [_entry("gal-1", sound="True")]},
        )
        run = read_run(path)
        assert run is not None and run.item_limit == 5 and not run.reportable


class TestOneItem:
    def test_it_reads_back_steps_claims_and_both_instruments(self, tmp_path: Path) -> None:
        path = _downstream(
            tmp_path,
            "rq5_small_open_retrieval",
            "r1",
            summary=SUMMARY,
            checkpoints={REJUDGED: [_entry("gal-1", sound="True"), _entry("gal-2", sound="False")]},
        )
        run = read_run(path)
        assert run is not None and item_ids(run) == ["gal-1", "gal-2"]
        assert item_count(run) == 2  # counted from lines, never decoded
        item = load_item(run, "gal-2")
        assert item is not None and item.stratum == "fully_verifiable"
        (attempt,) = item.attempts
        assert [s.statement for s in attempt.steps] == ["det(A) = -2", "rank(A) = 2"]
        assert attempt.steps[0].claims[0].outcome.value == "refuted"
        assert not attempt.steps[0].claims[0].detail_withheld_from_model  # no loop
        assert attempt.steps[1].outcome is None  # no claim: grey, not verified
        assert attempt.judge.overall_is_sound is False and attempt.judge.unsound == 2
        assert load_item(run, "nope") is None


class TestConditionsStayApart:
    def test_two_cells_of_one_experiment_are_two_runs(self, tmp_path: Path) -> None:
        _downstream(
            tmp_path,
            "rq1_downstream_baseline_fixed",
            "r1",
            summary=SUMMARY,
            checkpoints={PLAIN: [_entry("gal-1", sound="True")]},
        )
        _downstream(
            tmp_path,
            "rq1_downstream_baseline_fixed",
            "r2",
            created="2026-09-21T00:00:00",
            summary={"size": 2048, "k": 5},
            notes=OLD_NOTE.format(2048, 5),
            checkpoints={
                f".checkpoint-{HASH[:16]}.size2048.k5.jsonl": [_entry("gal-1", sound="True")]
            },
        )
        assert sorted(r.cell or "" for r in latest(find_runs(tmp_path))) == sorted(
            ["size2048.k5", CELL]
        )


def _app_with(tmp_path: Path, results: Path, extra: Path) -> TestClient:
    library = Library(root=REPO, results=results, environ={}, extra_results=(extra,))
    return TestClient(create_app(library, static=None))


class TestTheSelector:
    def test_the_cache_root_is_read_and_a_run_found_twice_is_listed_once(
        self, tmp_path: Path
    ) -> None:
        results, cache = tmp_path / "results", tmp_path / "cache"
        for root in (results, cache):
            _downstream(
                root,
                "rq5_small_open_retrieval",
                "r1",
                summary=SUMMARY,
                checkpoints={REJUDGED: [_entry("gal-1", sound="True")]},
            )
        _downstream(
            cache,
            "rq5_qwen3_retrieval",
            "q1",
            summary=SUMMARY,
            model="Qwen/Qwen3-235B-A22B-Instruct-2507-FP8",
            checkpoints={REJUDGED: [_entry("gal-1", sound="True")]},
        )
        client = _app_with(tmp_path, results, cache)
        listed = client.get("/api/solutions").json()
        assert sorted(s["experiment_id"] for s in listed) == [
            "rq5_qwen3_retrieval",
            "rq5_small_open_retrieval",
        ]
        runs = client.get("/api/runs").json()
        assert {(r["experiment_id"], r["cell"], r["rejudged"]) for r in runs} == {
            ("rq5_small_open_retrieval", CELL, True),
            ("rq5_qwen3_retrieval", CELL, True),
        }
        key = next(s["key"] for s in listed if s["experiment_id"] == "rq5_qwen3_retrieval")
        item = client.get(f"/api/runs/{key}/items/gal-1").json()
        assert len(item["record"]["attempts"][0]["steps"]) == 2

    def test_rq2s_controls_and_the_open_model_runs_d138_announces_are_offered(
        self, tmp_path: Path
    ) -> None:
        results = tmp_path / "results"
        for experiment in ("rq2_fixed_pipeline_control", "rq2_open_small_open_control"):
            _downstream(
                results,
                experiment,
                "c1",
                context_query="reformulated",
                checkpoints={REJUDGED: [_entry("gal-1", sound="True")]},
            )
        _downstream(  # an RQ1 arm: a chunking condition, not a model comparison
            results,
            "rq1_downstream_unit_atomic",
            "u1",
            summary=SUMMARY,
            checkpoints={REJUDGED: [_entry("gal-1", sound="True")]},
        )
        listed = _app_with(tmp_path, results, tmp_path / "none").get("/api/solutions").json()
        assert sorted(s["experiment_id"] for s in listed) == [
            "rq2_fixed_pipeline_control",
            "rq2_open_small_open_control",
        ]


def test_the_extra_roots_come_from_the_config_with_home_expanded() -> None:
    roots = extra_results_roots(REPO / "webapp/config/solver.yaml")
    assert roots and all(r.is_absolute() and "~" not in str(r) for r in roots)


def test_a_config_naming_no_roots_adds_none(tmp_path: Path) -> None:
    config = tmp_path / "c.yaml"
    config.write_text("extras: {}\n")
    assert extra_results_roots(config) == ()


def _long_context(root: Path, run_id: str, position: str, *, rejudged: bool) -> Path:
    run = root / "rq4_long_context" / "rq4_long_context" / run_id
    run.mkdir(parents=True, exist_ok=True)
    (run / "run_manifest.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "experiment_id": "rq4_long_context",
                "created_at": "2026-09-15T00:00:00",
                "config_hash": HASH,
                "git": {"commit": "fedcba9876543210", "branch": "stable", "dirty": False},
                "config_snapshot": {"llm_backend": {"params": {"model_id": LLAMA}}},
            }
        )
    )
    (run / "summary_long_context.json").write_text(json.dumps({"position": position}))
    entries = [_entry("gal-1", sound="true")]
    names = [f".checkpoint-{HASH[:16]}.{position}.jsonl"]
    if rejudged:
        names.append(f".checkpoint-{HASH[:16]}.rejudged.{position}.jsonl")
    for name in names:
        (run.parent / name).write_text("".join(json.dumps(e) + "\n" for e in entries))
    return run


def test_a_long_context_run_reads_the_checkpoint_of_its_own_ordering(tmp_path: Path) -> None:
    _long_context(tmp_path, "aaa", "book_order", rejudged=True)
    _long_context(tmp_path, "bbb", "relevant_middle", rejudged=False)
    runs = {r.run_id: r for r in find_runs(tmp_path)}
    first, second = runs["aaa"], runs["bbb"]
    assert first.shape == "downstream" and first.cell == "long context, book_order"
    assert first.rejudged and first.checkpoint is not None
    assert first.checkpoint.name.endswith(".rejudged.book_order.jsonl")
    assert second.cell == "long context, relevant_middle" and not second.rejudged
    assert second.checkpoint is not None and second.checkpoint.name.endswith(
        ".relevant_middle.jsonl"
    )
    assert item_ids(first) == ["gal-1"]


def test_a_long_context_run_without_its_checkpoint_is_not_listed(tmp_path: Path) -> None:
    run = _long_context(tmp_path, "aaa", "book_order", rejudged=False)
    for checkpoint in run.parent.glob(".checkpoint-*"):
        checkpoint.unlink()
    assert read_run(run) is None
