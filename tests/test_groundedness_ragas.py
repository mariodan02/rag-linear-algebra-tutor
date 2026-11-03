"""RAGAS groundedness (D129): same inputs as the human sheet, and the rule fixed in advance."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    path = REPO / "scripts" / "groundedness_ragas.py"
    spec = importlib.util.spec_from_file_location("groundedness_ragas", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


g = _load()

BLOCK = """
**Problema**

Trovare il rango di A.

**Soluzione**

1. Riduciamo A
a scala.
2. Il rango è 2.

**Materiale che il sistema aveva davanti**

<details><summary>brano 1</summary>

Il rango è il numero di righe non nulle.

</details>

<details><summary>brano 2</summary>

Altro testo.

</details>
"""


def test_problem_steps_and_passages_come_from_the_sheet() -> None:
    problem, steps, passages = g.parse(BLOCK)
    assert problem == "Trovare il rango di A."
    assert steps == ["Riduciamo A a scala.", "Il rango è 2."]
    assert passages == ["Il rango è il numero di righe non nulle.", "Altro testo."]


@pytest.mark.parametrize(
    ("score", "value"),
    [(1.0, "supportato"), (0.99, "non_supportato"), (0.0, "non_supportato"), (math.nan, "")],
)
def test_the_rule_of_d129(score: float, value: str) -> None:
    assert g.verdict(score)[0] == value


def test_the_contradicted_value_is_never_produced() -> None:
    assert {g.verdict(s)[0] for s in (0.0, 0.5, 1.0, math.nan)} <= {
        "supportato",
        "non_supportato",
        "",
    }


def test_a_sheet_and_a_blank_file_with_different_steps_are_refused(tmp_path: Path) -> None:
    (tmp_path / "scheda_allineamento.md").write_text("# h\n\n## S001\n" + BLOCK, encoding="utf-8")
    (tmp_path / "codifica_fondatezza.csv").write_text(
        "blind_code,unit,criterion,value,note\nS001,passo 1,fondatezza,,\n", encoding="utf-8"
    )
    with pytest.raises(SystemExit):
        g.plan(tmp_path)


def test_the_checkpoint_survives_a_truncated_line(tmp_path: Path) -> None:
    path = tmp_path / "c.jsonl"
    path.write_text('{"key": "S001|passo 1", "score": 1.0}\n{"key": "S0', encoding="utf-8")
    assert g.read_checkpoint(path) == {"S001|passo 1": 1.0}
