"""L'indice delle run: nomi dei tag, decisioni lette e non dedotte."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "run_index", Path(__file__).resolve().parent.parent / "scripts" / "run_index.py"
)
assert _SPEC and _SPEC.loader
run_index = importlib.util.module_from_spec(_SPEC)
sys.modules["run_index"] = run_index
_SPEC.loader.exec_module(run_index)


def _manifest(tmp: Path, sub: str, run_id: str, commit: str, **extra: object) -> None:
    folder = tmp / "results" / sub / run_id
    folder.mkdir(parents=True)
    body = {
        "run_id": run_id,
        "experiment_id": "rq9_demo",
        "research_question": "rq9",
        "created_at": "2026-09-01T00:00:00+00:00",
        "git": {"commit": commit, "dirty": False},
        "config_snapshot": {"description": "demo"},
        **extra,
    }
    (folder / "run_manifest.json").write_text(json.dumps(body), encoding="utf-8")


def test_the_tag_names_the_experiment_and_the_commit() -> None:
    assert run_index.tag_name("rq5_x", "f958b249628d") == "run/rq5_x/f958b24"


def test_runs_at_one_commit_share_one_tag(tmp_path: Path) -> None:
    _manifest(tmp_path, "demo", "a1", "0" * 40)
    _manifest(tmp_path, "demo", "b2", "0" * 40)
    runs = run_index.load_runs(tmp_path / "results")
    assert {r.tag for r in runs} == {"run/rq9_demo/0000000"}
    assert "a1" in run_index.tag_message(runs) and "b2" in run_index.tag_message(runs)


def test_decisions_are_read_from_the_manifest_only(tmp_path: Path) -> None:
    _manifest(tmp_path, "demo", "a1", "0" * 40, notes="see D113 and D7; not AD5")
    _manifest(tmp_path, "_superseded/demo", "b2", "1" * 40)
    first, second = run_index.load_runs(tmp_path / "results")
    by_id = {first.run_id: first, second.run_id: second}
    assert by_id["a1"].decisions == ("D7", "D113")
    assert by_id["b2"].decisions == ()
    assert by_id["b2"].superseded and not by_id["a1"].superseded
