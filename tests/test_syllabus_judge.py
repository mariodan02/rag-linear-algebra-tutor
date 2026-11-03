"""Syllabus conformity (D130): checklist ids checked, and unmatched invocations kept in full."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import yaml

REPO = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    path = REPO / "scripts" / "syllabus_judge.py"
    spec = importlib.util.spec_from_file_location("syllabus_judge", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


s = _load()
TEXT, IDS = s.checklist_text(
    yaml.safe_load((REPO / "eval_sets/syllabus/checklist.yaml").read_text(encoding="utf-8"))
)
ONE = sorted(IDS)[0]


def test_the_whole_checklist_goes_into_the_prompt() -> None:
    assert len(IDS) == len(TEXT.splitlines()) and ONE in TEXT


def test_an_invented_id_or_a_step_that_does_not_exist_is_refused() -> None:
    ok = {"invocations": [{"step": 1, "used": "rango", "checklist_id": ONE}]}
    assert s.valid(ok, 2, IDS)
    assert not s.valid(
        {"invocations": [{"step": 1, "used": "x", "checklist_id": "no_such"}]}, 2, IDS
    )
    assert not s.valid({"invocations": [{"step": 3, "used": "x", "checklist_id": None}]}, 2, IDS)


def test_nothing_but_arithmetic_is_an_empty_valid_list() -> None:
    assert s.valid({"invocations": []}, 2, IDS)


def test_unmatched_invocations_are_written_in_full_and_a_silent_solution_is_marked() -> None:
    replies = {
        "S001": {"invocations": [{"step": 2, "used": "forma di  Jordan", "checklist_id": None}]},
        "S002": None,
    }
    table = s.rows(replies, ["S001", "S002"])
    assert table[0]["used"] == "forma di Jordan" and table[0]["in_checklist"] == "0"
    assert table[1]["in_checklist"] == "" and table[1]["note"].startswith("indeciso")


CORRECTIONS = yaml.safe_load(
    (REPO / "eval_sets/syllabus/judge_id_corrections.yaml").read_text(encoding="utf-8")
)["entries"]


def test_every_correction_leads_from_a_wrong_id_to_a_real_one() -> None:
    assert CORRECTIONS
    assert not set(CORRECTIONS) & IDS
    assert set(CORRECTIONS.values()) <= IDS


def test_a_misspelled_id_is_corrected_and_the_string_null_is_null() -> None:
    wrong, right = next(iter(CORRECTIONS.items()))
    reply = {
        "invocations": [
            {"step": 1, "used": "x", "checklist_id": wrong},
            {"step": 2, "used": "y", "checklist_id": "null"},
        ]
    }
    fixed = s.correct(reply, CORRECTIONS)
    assert [i["checklist_id"] for i in fixed["invocations"]] == [right, None]
    assert reply["invocations"][0]["checklist_id"] == wrong  # l'originale non cambia
    assert s.valid(fixed, 2, IDS)


def test_a_concept_with_no_entry_stays_without_outcome() -> None:
    reply = {"invocations": [{"step": 1, "used": "x", "checklist_id": "definition_matrice"}]}
    assert "definition_matrice" not in CORRECTIONS
    assert not s.valid(s.correct(reply, CORRECTIONS), 1, IDS)


def test_recover_fills_only_solutions_without_outcome_and_calls_nothing(tmp_path: Path) -> None:
    wrong, right = next(iter(CORRECTIONS.items()))
    bad = {"invocations": [{"step": 1, "used": "x", "checklist_id": "definition_matrice"}]}
    fixable = {"invocations": [{"step": 1, "used": "x", "checklist_id": wrong}]}
    lines = [
        {"code": "S001", "reason": "r", "reply": fixable},
        {"code": "S002", "reason": "r", "reply": bad},
        {"code": "S003", "reason": "r", "reply": fixable},
    ]
    (tmp_path / ".scartate_programma.jsonl").write_text(
        "".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8"
    )
    checkpoint = tmp_path / ".checkpoint_programma.jsonl"
    done = {"S003": {"invocations": []}}
    items = {"S001": ["a"], "S002": ["a"], "S003": ["a"]}
    replies = s.recover(items, IDS, done, checkpoint, CORRECTIONS)
    assert replies["S001"]["invocations"][0]["checklist_id"] == right
    assert "S002" not in replies and replies["S003"] == {"invocations": []}
    assert s.read_checkpoint(checkpoint) == {"S001": replies["S001"]}


def test_a_solution_of_plain_arithmetic_keeps_its_row() -> None:
    table = s.rows({"S001": {"invocations": []}}, ["S001"])
    assert len(table) == 1 and table[0]["note"] == "nessuna invocazione"
