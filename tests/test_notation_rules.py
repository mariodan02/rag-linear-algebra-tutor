"""The notation rules of D129: one per convention, and «undecided» where a rule cannot tell."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    path = REPO / "scripts" / "notation_rules.py"
    spec = importlib.util.spec_from_file_location("notation_rules", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rules = _load()
C, N, NA, U = rules.CONFORME, rules.NON_CONFORME, rules.NON_APPLICABILE, rules.INDECISO


@pytest.mark.parametrize(
    ("criterion", "text", "expected"),
    [
        ("matrix_round_delimiters", "A = [[1, 2], [3, 4]].", N),
        ("matrix_round_delimiters", r"A = \begin{pmatrix} 1 & 2 \end{pmatrix}", C),
        # seen in the development solutions: not a matrix
        ("matrix_round_delimiters", "n·( (x,y,z) - Q ) = 0", NA),
        ("vector_as_row_tuple", "il vettore v = (1, -4, 0)", C),
        ("vector_as_row_tuple", "R2 <- R2 - 2R1 → [0, -5, 4]; v = (1, 2)", C),
        ("vector_as_row_tuple", "il vettore b = [0, 0, 1]", U),
        ("vector_as_row_tuple", "il sistema ha una sola soluzione", NA),
        ("kernel_symbol", "dim ker f = 1", C),
        ("kernel_symbol", "Ker(f) ha dimensione 1", N),
        ("kernel_symbol", "il nucleo ha dimensione 1", NA),
        ("image_symbol", "dim Im f = 2", C),
        ("image_symbol", "l'immagine ha dimensione 2", NA),
        ("rank_symbol", "quindi rk(A) = 3", C),
        ("rank_symbol", "quindi rg(A) = 3", N),
        ("rank_symbol", "il rango di A è 3", NA),
        ("orthogonal_complement", "(ker f)⊥ = span", C),
        ("orthogonal_complement", "il complemento ortogonale di W", U),
        ("eigenvalue_symbol", "gli autovalori sono λ = 1 e λ = 2", C),
        ("eigenvalue_symbol", "gli autovalori t = 1", N),
        # λ as a parameter, with no eigenvalue in sight
        ("eigenvalue_symbol", "se λ ≠ -1 il sistema è compatibile", NA),
        ("multiplicity_symbols", "m_a(1) = 2 e m_g(1) = 1", C),
        ("multiplicity_symbols", "la molteplicità algebrica è 2", NA),
        ("scalar_product_dot", "u·v = u1 v1 + 3 u2 v2", C),
        ("scalar_product_dot", "(1,2)·(3,4) = 11", C),
        # a span in angle brackets is not a scalar product
        ("scalar_product_dot", "ker f = ⟨(0,1,1)⟩", NA),
        ("scalar_product_dot", "il prodotto scalare ⟨u, v⟩ = 3", U),
        # a number times a vector is not a scalar product
        ("scalar_product_dot", "le soluzioni sono y·(0,1,1)", NA),
    ],
)
def test_each_rule_on_the_cases_it_was_written_for(
    criterion: str, text: str, expected: str
) -> None:
    value, reason = rules.RULES[criterion](text)
    assert value == expected, reason


def test_only_the_solution_is_read_not_the_problem_or_the_passages() -> None:
    sheet = (
        "# h\n\n## S001\n\n**Problema**\n\nKer(f)\n\n**Soluzione**\n\n1. dim ker f = 1\n\n"
        "**Materiale che il sistema aveva davanti**\n\nrg(A)\n"
    )
    assert rules.solutions(sheet) == {"S001": "1. dim ker f = 1"}


def test_the_filled_sheet_keeps_the_rows_and_says_why() -> None:
    rows = [
        {
            "blind_code": "S001",
            "unit": "soluzione",
            "criterion": "rank_symbol",
            "value": "",
            "note": "",
        }
    ]
    filled = rules.code(rows, {"S001": "rg(A) = 2"})
    assert filled[0]["value"] == N and "rango" in filled[0]["note"]


def test_an_undecided_box_stays_empty_and_is_labelled() -> None:
    rows = [
        {
            "blind_code": "S001",
            "unit": "soluzione",
            "criterion": "vector_as_row_tuple",
            "value": "",
            "note": "",
        }
    ]
    filled = rules.code(rows, {"S001": "b = [0, 0, 1]"})
    assert filled[0]["value"] == "" and filled[0]["note"].startswith("indeciso")


def test_a_convention_without_a_rule_is_refused() -> None:
    rows = [
        {
            "blind_code": "S001",
            "unit": "soluzione",
            "criterion": "new_convention",
            "value": "",
            "note": "",
        }
    ]
    with pytest.raises(SystemExit):
        rules.code(rows, {"S001": "x"})


def test_every_convention_of_the_rubric_has_a_rule() -> None:
    import yaml

    rubric = yaml.safe_load((REPO / "eval_sets/notation/rubric.yaml").read_text(encoding="utf-8"))
    assert {c["id"] for c in rubric["conventions"]} == set(rules.RULES)
