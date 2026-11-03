"""Method adherence (D142): the sheet hides the arm, the judge's reply is read safely,
and the result counts what D142 declares and nothing else."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


sheet = _load("method_sheet")
judge = _load("method_judge")
result = _load("method_result")


def test_the_block_shows_the_three_texts_and_no_arm() -> None:
    block = sheet.sheet_block("M0001", "Calcolare det A.", "Laplace su c1.", ["Sarrus.", "det=2"])
    assert "Calcolare det A." in block and "Laplace su c1." in block and "2. det=2" in block
    assert "retrieval" not in block.lower() and "nemotron" not in block.lower()


def test_only_items_the_book_solves_and_every_arm_solved_enter() -> None:
    runs = {("n", "no_retrieval"): {"a": ["x"], "b": ["x"]}, ("n", "retrieval"): {"a": ["y"]}}
    assert sheet.common_items(runs, {"a", "b"}) == ["a"]
    assert sheet.common_items(runs, {"b"}) == []


def test_the_reply_is_read_after_the_reasoning() -> None:
    reply = (
        '<think>maybe {"verdict": "different"}</think>\n{"book_method": "Laplace", '
        '"solution_method": "Sarrus", "verdict": "different"}'
    )
    assert judge.parse(reply)["solution_method"] == "Sarrus"
    with pytest.raises(ValueError):
        judge.parse("no json here")


def test_a_verdict_outside_the_three_is_no_verdict() -> None:
    ok = {"book_method": "a", "solution_method": "b", "verdict": "same"}
    assert judge.valid(ok)
    assert not judge.valid(dict(ok, verdict="similar"))
    assert not judge.valid({"verdict": "same"})


def test_a_silent_judge_leaves_the_row_empty_with_the_reason() -> None:
    rows = [
        {"blind_code": c, "verdict": "", "book_method": "", "solution_method": "", "note": ""}
        for c in ("M0001", "M0002")
    ]
    filled = judge.fill(
        rows,
        {"M0001": {"book_method": "a", "solution_method": "b", "verdict": "same"}, "M0002": None},
    )
    assert filled[0]["verdict"] == "same" and filled[1]["verdict"] == ""
    assert filled[1]["note"].startswith("indeciso")


FOUND = {
    ("i1", "n", "no_retrieval"): "different",
    ("i1", "n", "retrieval"): "same",
    ("i2", "n", "no_retrieval"): "same",
    ("i2", "n", "retrieval"): "same",
    ("i3", "n", "no_retrieval"): "not_comparable",
    ("i3", "n", "retrieval"): "same",
    ("i4", "n", "no_retrieval"): "",
    ("i4", "n", "retrieval"): "different",
}


def test_shares_count_comparable_solutions_and_set_the_missing_apart() -> None:
    rows = {r["arm"]: r for r in result.shares(FOUND)}
    assert rows["no_retrieval"]["comparable"] == 2 and rows["no_retrieval"]["same"] == 1
    assert rows["no_retrieval"]["undecided"] == 1
    assert rows["retrieval"]["comparable"] == 4 and rows["retrieval"]["same"] == 3


def test_the_paired_test_uses_only_items_comparable_in_both_arms() -> None:
    (row,) = result.paired(FOUND, result._script("paired_tests").mcnemar_exact)
    assert row["both_comparable"] == 2
    assert (row["only_retrieval"], row["only_no_retrieval"]) == (1, 0)


def test_validation_compares_same_against_the_rest() -> None:
    author = {("i1", "n", "no_retrieval"): "not_comparable", ("i2", "n", "no_retrieval"): "same"}
    found = result.validation(author, FOUND, result._script("automatic_coding_result").kappa)
    assert found["both_decided"] == 2 and found["agreement"] == 1.0


def test_the_cross_reads_per_stratum_and_sets_unjudged_solutions_apart() -> None:
    found = {
        ("i1", "n", "no_retrieval"): "different",
        ("i1", "n", "retrieval"): "same",
        ("i2", "n", "no_retrieval"): "same",
        ("i2", "n", "retrieval"): "same",
        ("i3", "n", "no_retrieval"): "same",
        ("i3", "n", "retrieval"): "different",
    }
    sound = {
        ("i1", "n", "no_retrieval"): ("fully_verifiable", True),
        ("i1", "n", "retrieval"): ("fully_verifiable", True),
        ("i2", "n", "no_retrieval"): ("fully_verifiable", True),
        ("i2", "n", "retrieval"): ("fully_verifiable", None),
        ("i3", "n", "no_retrieval"): ("not_verifiable", False),
        ("i3", "n", "retrieval"): ("not_verifiable", True),
    }
    per_arm, per_pair = result.crossed(found, sound)
    cell = {(r["stratum"], r["arm"]): r for r in per_arm}
    assert cell[("fully_verifiable", "retrieval")]["sound_same"] == 1
    assert cell[("fully_verifiable", "retrieval")]["left_out"] == 1
    assert cell[("not_verifiable", "no_retrieval")]["unsound_same"] == 1
    both = {r["stratum"]: r for r in per_pair}
    assert both["fully_verifiable"]["sound_comparable_in_both"] == 1
    assert both["fully_verifiable"]["method_differs"] == 1
    assert both["fully_verifiable"]["to_book_with_retrieval"] == 1
    assert both["fully_verifiable"]["from_book_with_retrieval"] == 0
    assert both["fully_verifiable"]["left_out"] == 1
    assert both["not_verifiable"]["sound_comparable_in_both"] == 0


page = _load("method_page")


def test_the_page_drops_the_book_apparatus_and_keeps_the_mathematics() -> None:
    tex = "\\begin{proof}\n{\\Large b) }\n(Prop. \\ref{prop 30}, pag. \\pageref\n{prop 30}) $\\func{Im}f$"
    text = page.clean(tex)
    assert "<b>b)</b>" in text and "Prop. [rif.])" in text
    assert "pageref" not in text and "proof" not in text and "\\operatorname{Im}" in text


def test_the_page_refuses_an_input_that_could_carry_the_arm(tmp_path: Path) -> None:
    (tmp_path / "ingressi_metodo.jsonl").write_text(
        '{"code": "M0001", "problem": "p", "book": "b", "steps": [], "arm": "retrieval"}\n',
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        page.records(tmp_path)


def test_the_prompt_carries_the_authors_criterion_and_not_the_retired_example() -> None:
    text = judge.INSTRUCTIONS
    assert "Laplace" not in text and "Sarrus" not in text
    assert "technical detail" in text and "several parts" in text and "extra steps" in text


def _csv(path: Path, rows: list[dict[str, str]]) -> None:
    import csv

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_a_run_reaches_the_thesis_tables_with_every_count(tmp_path: Path) -> None:
    """Key, judge, validation and checkpoints in; five tables out, the judge named."""
    import json

    tables = _load("make_tables")
    checkpoints = {}
    for arm, sound in (("no_retrieval", [True, True]), ("retrieval", [True, False])):
        path = tmp_path / f"{arm}.jsonl"
        path.write_text(
            "".join(
                json.dumps(
                    {
                        "result": {
                            "item_id": f"i{n}",
                            "stratum": "fully_verifiable",
                            "judge_sound": s,
                        }
                    }
                )
                + "\n"
                for n, s in enumerate(sound, 1)
            ),
            encoding="utf-8",
        )
        checkpoints[arm] = str(path)
    run_sheet, validation = tmp_path / "run", tmp_path / "validation"
    run_sheet.mkdir()
    validation.mkdir()
    key = [
        {
            "blind_code": f"M{n}",
            "item_id": item,
            "pair": "nemotron",
            "arm": arm,
            "run_dir": checkpoints[arm],
            "seed": "1",
            "n_steps": "2",
        }
        for n, (item, arm) in enumerate(
            [
                ("i1", "no_retrieval"),
                ("i1", "retrieval"),
                ("i2", "no_retrieval"),
                ("i2", "retrieval"),
            ]
        )
    ]
    verdicts = ["different", "same", "same", "same"]
    coded = [
        {
            "blind_code": k["blind_code"],
            "verdict": v,
            "book_method": "",
            "solution_method": "",
            "note": "",
        }
        for k, v in zip(key, verdicts, strict=True)
    ]
    _csv(run_sheet / "chiave_metodo.csv", key)
    _csv(validation / "chiave_metodo.csv", key)
    _csv(validation / "codifica_metodo.csv", coded)
    judged = tmp_path / "judged"
    judged.mkdir()
    _csv(judged / "codifica_metodo.csv", coded)
    out = tmp_path / "results"
    assert (
        result.main(
            [
                str(run_sheet),
                str(judged),
                "--validation",
                str(validation),
                "--judge",
                "Qwen/Qwen3.6-35B-A3B",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    built = tables.method_tables(out)
    assert set(built) == {
        "method_adherence.tex",
        "method_paired.tex",
        "method_validation.tex",
        "method_cross.tex",
        "method_sound_both.tex",
    }
    assert "Qwen/Qwen3.6-35B-A3B" in built["method_adherence.tex"]
    assert (
        "Nemotron-3-Super & With retrieval & 2 & 0 & 2 & 2 & 1.000" in built["method_adherence.tex"]
    )
    assert (
        "Nemotron-3-Super & Without retrieval & 2 & 0 & 2 & 1 & 0.500"
        in built["method_adherence.tex"]
    )
    assert "Nemotron-3-Super & 2 & 1 & 0 & 1.0000" in built["method_paired.tex"]
    assert "4 & 4 & 1.000" in built["method_validation.tex"]


def test_the_cost_adds_up_and_survives_a_restart(tmp_path: Path) -> None:
    import argparse
    import json

    args = argparse.Namespace(price_in=0.1, price_out=0.95)
    call = {"prompt_tokens": 2_000_000, "completion_tokens": 1_000_000}
    assert abs(judge.cost(call, args) - 1.15) < 1e-9
    path = tmp_path / ".checkpoint_metodo.jsonl"
    path.write_text(
        json.dumps({"code": "M1", "reply": None, "calls": [call, call]}) + "\n" + "garbage\n",
        encoding="utf-8",
    )
    assert abs(judge.checkpoint_cost(path, args) - 2.30) < 1e-9


def test_the_budget_stops_calls_and_leaves_the_item_to_do(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Past the cap no call is made, and nothing is written: the item stays to do."""
    import argparse
    import asyncio
    import sys
    import types

    calls: list[str] = []

    class _Client:
        def __init__(self, **_: object) -> None:
            self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))

        async def create(self, **_: object) -> object:
            calls.append("x")
            raise AssertionError("no call may be made past the budget")

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(AsyncOpenAI=_Client))
    monkeypatch.setattr(judge, "spent", [5.0])
    args = argparse.Namespace(
        api_key_env="",
        base_url="http://x",
        timeout=1.0,
        concurrency=1,
        extra_body="",
        model="m",
        max_tokens=10,
        budget_usd=5.0,
        price_in=0.1,
        price_out=0.95,
    )
    checkpoint = tmp_path / ".checkpoint_metodo.jsonl"
    record = {"code": "M1", "problem": "p", "book": "b", "steps": ["s"]}
    replies = asyncio.run(judge.judge_all([record], {}, checkpoint, args))
    assert calls == [] and replies["M1"] is None and not checkpoint.exists()
