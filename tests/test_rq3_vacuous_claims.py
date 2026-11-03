"""Il conteggio delle asserzioni vuote usa la guardia, e nient'altro (D104).

Un conteggio con una regola propria potrebbe divergere dal codice che la corsa
successiva usa, e il primo conto di questa voce ne e' la prova: 31 invece di 32,
per due grafie della base canonica. Qui si tiene che il criterio sia uno solo.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest
from pydantic import ValidationError

from linalg_rag.types import ClaimKind
from linalg_rag.verification.schema import ClaimEnvelope
from linalg_rag.verification.symbols import AlgebraicField

REPO = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    path = REPO / "scripts" / "rq3_vacuous_claims.py"
    spec = importlib.util.spec_from_file_location("rq3_vacuous_claims", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _map(second: list[list[str]]) -> dict[str, object]:
    return {
        "kind": ClaimKind.LINEAR_MAP_MATRIX.value,
        "field": AlgebraicField.QQ.value,
        "matrix": [["3", "0"], ["4", "1"]],
        "vectors": [["1", "0"], ["0", "1"]],
        "second_matrix": [["3", "0"], ["4", "1"]],
        "second_vectors": second,
    }


class TestTheGuardIsTheOnlyCriterion:
    def test_a_vacuous_map_is_counted(self) -> None:
        module = _load()
        assert module.is_vacuous(json.dumps(_map([["1", "0"], ["0", "1"]]))) is True

    def test_a_real_assertion_is_not(self) -> None:
        module = _load()
        assert module.is_vacuous(json.dumps(_map([["1", "1"], ["0", "1"]]))) is False

    def test_a_claim_malformed_for_another_reason_is_not_counted(self) -> None:
        """Rifiutato si', ma non perche' vuoto: non e' affare di questo conteggio."""
        module = _load()
        assert module.is_vacuous(json.dumps({"kind": "rank", "field": "QQ"})) is None
        assert module.is_vacuous("non json") is None


class TestEveryTautologyRefusalCarriesTheMark:
    """Il conteggio distingue "vuota" da "malformata" leggendo una frase del
    messaggio. Se un rifiuto la perdesse, quelle asserzioni sparirebbero dal
    conto in silenzio."""

    @pytest.mark.parametrize(
        "payload",
        [
            _map([["1", "0"], ["0", "1"]]),
            {
                "kind": ClaimKind.MATRIX_EQUALITY.value,
                "field": "QQ",
                "matrix": [["1"]],
                "second_matrix": [["1"]],
            },
            {
                "kind": ClaimKind.CONIC_CANONICAL_FORM.value,
                "field": "QQ",
                "coefficients": ["1", "0", "1", "0", "0", "-1"],
                "second_coefficients": ["1", "0", "1", "0", "0", "-1"],
            },
        ],
    )
    def test_the_mark_is_in_the_message(self, payload: dict[str, object]) -> None:
        module = _load()
        with pytest.raises(ValidationError) as excinfo:
            ClaimEnvelope.model_validate(payload)
        assert module.VACUOUS_MARK in str(excinfo.value)


def _claim(
    claim_id: str, expression: dict[str, object], outcome: str, *, final: bool
) -> dict[str, str]:
    return {
        "item_id": "gal-p001-a",
        "claim_id": claim_id,
        "expression": json.dumps(expression),
        "outcome": outcome,
        "is_final": str(final),
    }


def _row(correct: str, derivation: str) -> dict[str, str]:
    return {
        "item_id": "gal-p001-a",
        "stratum": "fully_verifiable",
        "instrument": "cas",
        "correct": correct,
        "derivation": derivation,
    }


class TestTheRecountByItem:
    """Il riconteggio mette le vuote ad ABSTAINED e nient'altro, e solo dopo aver
    riprodotto la corsa."""

    REAL = _map([["1", "1"], ["0", "1"]])
    VACUOUS = _map([["1", "0"], ["0", "1"]])

    def test_a_final_answer_certified_only_by_a_vacuous_claim_is_no_longer_certified(self) -> None:
        module = _load()
        claims = [
            _claim("c0", self.REAL, "verified", final=False),
            _claim("c1", self.VACUOUS, "verified", final=True),
        ]
        stratum, official, recounted = module.recount(claims, [_row("True", "verified")])[
            "gal-p001-a"
        ]
        assert (stratum, official) == ("fully_verifiable", ("True", "verified"))
        assert recounted == ("", "abstained")

    def test_a_vacuous_claim_earlier_leaves_the_answer_and_takes_the_derivation(self) -> None:
        module = _load()
        claims = [
            _claim("c0", self.VACUOUS, "verified", final=False),
            _claim("c1", self.REAL, "verified", final=True),
        ]
        _, _, recounted = module.recount(claims, [_row("True", "verified")])["gal-p001-a"]
        assert recounted == ("True", "abstained")

    def test_a_recount_that_does_not_reproduce_the_run_is_refused(self) -> None:
        module = _load()
        claims = [_claim("c0", self.REAL, "verified", final=True)]
        with pytest.raises(SystemExit, match="non riproduce"):
            module.recount(claims, [_row("True", "refuted")])

    def test_items_without_claims_and_judge_rows_are_skipped(self) -> None:
        module = _load()
        judge = {**_row("True", ""), "instrument": "llm_judge"}
        other = {**_row("", ""), "item_id": "gal-p002-a"}
        claims = [_claim("c0", self.REAL, "verified", final=True)]
        assert set(module.recount(claims, [_row("True", "verified"), judge, other])) == {
            "gal-p001-a"
        }
