"""The automatic codings reduced to tables (D129, D130): agreement per criterion, rare values."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent


def _load(name: str) -> ModuleType:
    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


r = _load("automatic_coding_result")
tables = _load("make_tables")


def test_kappa_is_undefined_when_both_used_one_value() -> None:
    assert r.kappa(["0", "0"], ["0", "0"]) is None
    assert r.kappa(["1", "0"], ["1", "0"]) == pytest.approx(1.0)


def test_agreement_per_criterion_counts_the_rare_value_and_ends_with_the_overall() -> None:
    author = {("V01", "passo 1", "clarity"): "1", ("V01", "passo 1", "citation"): "0"}
    tool = {("V01", "passo 1", "clarity"): "1", ("V01", "passo 1", "citation"): "1"}
    rows = r.agreement(author, tool, "didactic", "1")
    by = {row["criterion"]: row for row in rows}
    assert by["citation"]["agree"] == 0 and by["citation"]["tool_rare"] == 1
    assert rows[-1]["criterion"] == "overall_not_reported" and rows[-1]["boxes"] == 2


def test_contradicted_counts_as_unsupported_and_undecided_boxes_are_left_out() -> None:
    author = {
        ("V01", "passo 1", "fondatezza"): "contraddetto",
        ("V01", "passo 2", "fondatezza"): "supportato",
    }
    tool = {
        ("V01", "passo 1", "fondatezza"): "non_supportato",
        ("V01", "passo 2", "fondatezza"): "",
    }
    rows = r.agreement(author, tool, "groundedness", "supportato")
    assert rows[0]["boxes"] == 1 and rows[0]["agree"] == 1


def test_a_box_the_author_decided_is_undecided_for_the_tool(tmp_path: Path) -> None:
    """D129: the author decides what a rule leaves undecided, and writes it into the
    rule's sheet. Read back as the rule's own decision, it agreed with the author by
    construction, and the boxes of one convention went from 8 to 10 on a rebuild."""
    sheet = tmp_path / "codifica_notazione.csv"
    sheet.write_text(
        "blind_code,unit,criterion,value,note\n"
        "S007,soluzione,vector_as_row_tuple,conforme,"
        '"deciso dall\'autore nella validazione (regola indecisa): indeciso: trasposto"\n'
        "S002,soluzione,vector_as_row_tuple,conforme,vettori come n-uple fra tonde\n",
        encoding="utf-8",
    )
    rename = {"S007": "V01", "S002": "V02"}
    tool = r.boxes(sheet, rename)
    assert tool[("V01", "soluzione", "vector_as_row_tuple")] == ""
    assert tool[("V02", "soluzione", "vector_as_row_tuple")] == "conforme"
    # The author's own sheet is read as it is: there every value is the author's.
    assert r.boxes(sheet)[("S007", "soluzione", "vector_as_row_tuple")] == "conforme"


def test_different_boxes_are_refused() -> None:
    with pytest.raises(SystemExit):
        r.agreement({("V01", "u", "c"): "1"}, {("V02", "u", "c"): "1"}, "didactic", "1")


def test_the_agreement_table_leaves_the_overall_row_out() -> None:
    rows = [
        {
            "instrument": "didactic",
            "criterion": "clarity",
            "boxes": "74",
            "share": "0.973",
            "kappa": "0.000",
            "author_rare": "72",
            "tool_rare": "74",
        },
        {
            "instrument": "didactic",
            "criterion": "overall_not_reported",
            "boxes": "430",
            "share": "0.877",
            "kappa": "0.752",
            "author_rare": "206",
            "tool_rare": "191",
        },
    ]
    tex = tables.coding_agreement_table(rows, "run-x")
    assert "clarity" in tex and "0.752" not in tex and "tab:coding-agreement" in tex


def test_the_syllabus_table_names_both_arms() -> None:
    syllabus = [
        {
            "arm": "rq2_fixed_pipeline_control",
            "solutions": "30",
            "solutions_without_outcome": "6",
            "invocations": "168",
            "in_checklist": "143",
            "not_in_checklist": "25",
            "solutions_with_unmatched": "12",
        }
    ]
    tex = tables.syllabus_attribution_table(
        syllabus,
        [{"arm": "rq2_fixed_pipeline_control", "solutions": "30", "attributed": "5"}],
        "run-x",
    )
    assert "Control" in tex and "143" in tex and "not validated" in tex
