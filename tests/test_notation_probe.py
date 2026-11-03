"""D146: the notation probe changes only the sentence it names, and counts both spellings.

A variant that touched anything else in the prompt would measure another change, and a
matrix in round parentheses written in plain text is invisible to the chapter's rule,
so the probe counts it on its own.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    path = REPO / "scripts" / "notation_probe.py"
    spec = importlib.util.spec_from_file_location("notation_probe", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


notation_probe = _load()


def test_each_arm_changes_only_the_notation_sentence() -> None:
    base = notation_probe.SOLVE_PROMPT.read_text(encoding="utf-8")
    assert notation_probe.variant(base, "attuale") == base
    for arm, sentence in notation_probe.ARMS.items():
        changed = notation_probe.variant(base, arm)
        assert changed.replace(sentence, notation_probe.NOTATION) == base


def test_a_prompt_without_the_sentence_is_refused() -> None:
    with pytest.raises(ValueError):
        notation_probe.variant("Scrivi in italiano.", "tonde")


def test_both_spellings_are_counted() -> None:
    rules = notation_probe._rules()
    square = notation_probe.classify("A = [[1, 2], [3, 4]]", rules)
    plain_round = notation_probe.classify("A = ((1, 2), (3, 4))", rules)
    assert square["regola"] == "non_conforme" and not square["tonde_testo"]
    assert plain_round["regola"] == "non_applicabile" and plain_round["tonde_testo"]
