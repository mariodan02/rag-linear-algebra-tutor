"""`scripts/rq3_agreement_check.py`: the two rules over three formalisations of a step (D139)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent


def _load() -> Any:
    path = REPO / "scripts" / "rq3_agreement_check.py"
    spec = importlib.util.spec_from_file_location("rq3_agreement_check", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


check = _load()
RANK_V = ("rank", "verified")
RANK_R = ("rank", "refuted")
DET_R = ("determinant_value", "refuted")


def test_a_verdict_another_formalisation_repeats_is_kept() -> None:
    assert check.rule_p(RANK_R, [None, RANK_R]) == RANK_R


def test_a_verdict_nothing_repeats_becomes_an_abstention() -> None:
    assert check.rule_p(RANK_R, [RANK_V, None]) == ("rank", "abstained")


def test_the_same_outcome_on_another_kind_is_not_agreement() -> None:
    assert check.rule_p(RANK_R, [DET_R, DET_R]) == ("rank", "abstained")


def test_rule_p_never_adds_a_verdict() -> None:
    for a in (None, ("rank", "abstained"), ("rank", "error")):
        assert check.rule_p(a, [RANK_V, RANK_V]) == a


def test_a_new_certification_needs_both_others_verified_on_one_kind() -> None:
    assert check.rule_g(None, [RANK_V, RANK_V])
    assert check.rule_g(("rank", "abstained"), [RANK_V, RANK_V])
    assert not check.rule_g(None, [RANK_V, None])
    assert not check.rule_g(None, [RANK_R, RANK_R])  # a refutation is never added
    assert not check.rule_g(RANK_R, [RANK_V, RANK_V])  # A already decided
