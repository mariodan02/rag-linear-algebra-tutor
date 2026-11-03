"""`scripts/rejudge.py`: where it writes, what it asks again, and what it leaves alone (D136)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from linalg_rag.evaluation.aggregation import CorrectnessRecord
from linalg_rag.evaluation.gal_harness import GalClaimRow, GalResult, GalStepRow
from linalg_rag.protocols import StepJudgement, ValidationReport
from linalg_rag.types import (
    ComponentProvenance,
    ContentRef,
    EvaluationItem,
    Instrument,
    VerifiabilityStratum,
)

REPO = Path(__file__).resolve().parent.parent
PATTERN = "a `steps` entry is not an object"


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("rejudge", REPO / "scripts" / "rejudge.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rejudge = _load()
PROV = ComponentProvenance(component="validator", implementation="t", config_hash="0" * 64)
ITEM = EvaluationItem(
    item_id="gal-1",
    topic="t",
    stratum=VerifiabilityStratum.FULLY,
    problem_ref=ContentRef(relative_path="problems/gal-1.tex"),
)


def _block(rationale: str | None, sound: bool | None = None) -> tuple[Any, Any, Any, Any]:
    result = GalResult(
        item_id="gal-1",
        stratum=VerifiabilityStratum.FULLY,
        solution_id="sol-1",
        n_steps=2,
        n_claims=1,
        cas_verified=1,
        judge_sound=sound,
        judge_rationale=rationale,
    )
    records = [
        CorrectnessRecord(
            item_id="gal-1", stratum=VerifiabilityStratum.FULLY, instrument=i, correct=c
        )
        for i, c in ((Instrument.CAS, True), (Instrument.LLM_JUDGE, sound))
    ]
    claims = [
        GalClaimRow(
            item_id="gal-1", step_index=1, claim_id="c1", kind="equality", outcome="verified"
        )
    ]
    steps = [
        GalStepRow(item_id="gal-1", step_index=i, statement=f"passo {i}", is_final=i == 1)
        for i in (0, 1)
    ]
    return rejudge._dump((result, records, claims, steps))


def _judge(sound: bool | None) -> Any:
    def ask(item: EvaluationItem, solution: Any) -> ValidationReport:
        assert [s.statement for s in solution.steps] == ["passo 0", "passo 1"]
        return ValidationReport(
            item_id=item.item_id,
            solution_id=solution.solution_id,
            step_judgements=tuple(StepJudgement(step_index=i, is_sound=sound) for i in (0, 1)),
            overall_is_sound=sound,
            rationale="ok" if sound is not None else "judge abstained: again",
            provenance=PROV,
        )

    return ask


def _never(item: Any, solution: Any) -> Any:
    raise AssertionError("an item the judge read was asked again")


class TestWhereItWrites:
    @pytest.mark.parametrize(
        "source, expected",
        [
            (".checkpoint-ab12.jsonl", ".checkpoint-ab12.rejudged.jsonl"),
            (
                ".checkpoint-ab12.size2048.k20.ctx28000.qreformulated.jsonl",
                ".checkpoint-ab12.rejudged.size2048.k20.ctx28000.qreformulated.jsonl",
            ),
            (
                ".checkpoint-ab12.regen3.search3.jsonl",
                ".checkpoint-ab12.rejudged.regen3.search3.jsonl",
            ),
            (".checkpoint-ab12.book_order.jsonl", ".checkpoint-ab12.rejudged.book_order.jsonl"),
        ],
    )
    def test_the_hash_and_the_suffix_the_readers_parse_are_kept(
        self, source: str, expected: str
    ) -> None:
        assert rejudge.output_name(Path("/r") / source).name == expected

    @pytest.mark.parametrize(
        "source", [".checkpoint-umath-ab12.jsonl", ".checkpoint-ab12.rejudged.jsonl", "results.csv"]
    )
    def test_what_it_cannot_or_must_not_judge_again_is_refused(self, source: str) -> None:
        with pytest.raises(SystemExit):
            rejudge.output_name(Path("/r") / source)


class TestAGalLine:
    def test_a_refused_judgement_is_asked_again_and_the_cas_kept(self) -> None:
        result, records, claims, steps = _block(f"judge abstained: {PATTERN}")
        payload = {"result": result, "records": records, "claims": claims, "steps": steps}
        line, asked, read = rejudge.rejudge_line(payload, _judge(False), {"gal-1": ITEM}, PATTERN)
        assert (asked, read) == (1, 1)
        assert line["result"]["judge_sound"] is False
        assert line["result"]["cas_verified"] == 1
        assert line["claims"] == claims
        judge = [r for r in line["records"] if r["instrument"] == "llm_judge"]
        cas = [r for r in line["records"] if r["instrument"] == "cas"]
        assert judge[0]["correct"] is False and cas[0]["correct"] is True
        assert [s["judge_is_sound"] for s in line["steps"]] == [False, False]

    def test_a_judgement_that_was_read_is_copied_as_it_is(self) -> None:
        result, records, claims, steps = _block("Correct.", sound=True)
        payload = {"result": result, "records": records, "claims": claims, "steps": steps}
        line, asked, _ = rejudge.rejudge_line(payload, _never, {}, PATTERN)
        assert asked == 0 and line == payload

    def test_a_judge_that_refuses_again_is_counted_as_still_refused(self) -> None:
        result, records, claims, steps = _block(f"judge abstained: {PATTERN}")
        payload = {"result": result, "records": records, "claims": claims, "steps": steps}
        _, asked, read = rejudge.rejudge_line(payload, _judge(None), {"gal-1": ITEM}, PATTERN)
        assert (asked, read) == (1, 0)


def test_an_rq2_line_is_asked_again_attempt_by_attempt() -> None:
    refused = _block(f"judge abstained: {PATTERN}")
    read = _block("Correct.", sound=True)
    payload = {
        "item_id": "gal-1",
        "attempts": [{"attempt": 0}, {"attempt": 1}],
        "results": [refused[0], read[0]],
        "records": [refused[1], read[1]],
        "claims": [refused[2], read[2]],
        "steps": [refused[3], read[3]],
    }
    line, asked, _ = rejudge.rejudge_line(payload, _judge(True), {"gal-1": ITEM}, PATTERN)
    assert asked == 1
    assert [r["judge_sound"] for r in line["results"]] == [True, True]
    assert line["results"][1] == read[0]
    assert line["attempts"] == payload["attempts"]


def test_the_last_line_of_an_item_is_the_one_kept() -> None:
    first = json.dumps({"result": {"item_id": "a"}, "n": 1})
    later = json.dumps({"result": {"item_id": "a"}, "n": 2})
    other = json.dumps({"result": {"item_id": "b"}, "n": 3})
    kept = rejudge.last_lines([first, other, later, "{truncated"])
    assert [p["n"] for p in kept] == [2, 3]
