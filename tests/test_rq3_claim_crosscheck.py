"""Il controllo incrociato del codificatore (D94).

Dove un codificatore contraddice il CAS, per molti tipi di asserzione si puo'
stabilire chi ha ragione rifacendo il conto sui campi del claim. Questi test
tengono le tre proprieta' che rendono quel conto una prova e non un'opinione:
decide l'asserzione COM'E' FORMALIZZATA, non trasforma un «non so» o un
controllo rotto in un verdetto, e guarda solo le discordanze.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    path = REPO / "scripts" / "rq3_claim_crosscheck.py"
    spec = importlib.util.spec_from_file_location("rq3_claim_crosscheck", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TestDecideReadsTheClaimAsFormalised:
    def test_rank_uses_the_integer_operand(self) -> None:
        """Il campo e' `integer`: indovinarlo `scalar` e' costato sei controlli
        falliti sulla prima corsa."""
        module = _load()
        m = [["1", "2"], ["2", "4"]]
        assert module.decide({"kind": "rank", "matrix": m, "integer": 1}) is True
        assert module.decide({"kind": "rank", "matrix": m, "integer": 2}) is False

    def test_a_true_eigenvector_is_true(self) -> None:
        """Il caso C0210: il codificatore diceva che [2,-1] non e' autovettore
        di [[1,2],[2,4]]; A v = 0 = 0 v."""
        module = _load()
        claim = {
            "kind": "eigenvectors",
            "matrix": [["1", "2"], ["2", "4"]],
            "vectors": [["2", "-1"]],
            "scalar": "0",
        }
        assert module.decide(claim) is True

    def test_the_zero_vector_is_never_an_eigenvector(self) -> None:
        module = _load()
        claim = {
            "kind": "eigenvectors",
            "matrix": [["1", "0"], ["0", "1"]],
            "vectors": [["0", "0"]],
            "scalar": "1",
        }
        assert module.decide(claim) is False

    def test_dependent_vectors_refute_independence(self) -> None:
        """Il caso C0096: il passo dice det = -3, ma v1 + v2 = v3."""
        module = _load()
        vectors = [["1", "-3", "-1"], ["-2", "1", "1"], ["-1", "-2", "0"]]
        assert (
            module.decide({"kind": "linear_independence", "vectors": vectors, "truth": True})
            is False
        )
        assert (
            module.decide({"kind": "linear_independence", "vectors": vectors, "truth": False})
            is True
        )

    def test_parameter_values_take_the_common_roots(self) -> None:
        """Il caso C0182: h^2 - 1 e h - h^2 si annullano insieme solo in 1."""
        module = _load()
        base = {
            "kind": "parameter_values",
            "parameter": "h",
            "field": "QQ",
            "vanishing": ["h**2 - 1", "h - h**2"],
        }
        assert module.decide({**base, "parameter_set": ["0"]}) is False
        assert module.decide({**base, "parameter_set": ["1"]}) is True

    def test_a_negated_equality_is_read_through_truth(self) -> None:
        module = _load()
        claim = {
            "kind": "equality",
            "scalar": "9*(7/3)**3 + 6*(7/3)**2 + 7/3 - 74",
            "second_scalar": "226/3",
            "truth": False,
        }
        assert module.decide(claim) is False

    def test_matrices_of_different_shape_are_not_equal(self) -> None:
        """Il caso C0097 faceva sollevare `ShapeError`: due matrici di forma
        diversa non sono uguali, e dirlo e' una risposta, non un fallimento."""
        module = _load()
        claim = {
            "kind": "matrix_equality",
            "matrix": [["1", "2", "3", "4"]],
            "second_matrix": [["1"]],
        }
        assert module.decide(claim) is False

    def test_the_dimension_of_an_image_is_the_rank(self) -> None:
        module = _load()
        claim = {
            "kind": "dimension",
            "integer": 1,
            "subspace": {"form": "image", "matrix": [["1", "2"], ["2", "4"]]},
        }
        assert module.decide(claim) is True

    def test_a_weighted_form_is_honoured(self) -> None:
        """Il caso che ha motivato D92: con la forma identita' il prodotto vale
        5, con i pesi (1,2,3) vale 15."""
        module = _load()
        vectors = [["-3", "0", "1"], ["0", "-3", "5"]]
        identity = [["1", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]]
        weighted = [["1", "0", "0"], ["0", "2", "0"], ["0", "0", "3"]]
        base = {"kind": "inner_product_value", "vectors": vectors, "scalar": "15"}
        assert module.decide({**base, "form": identity}) is False
        assert module.decide({**base, "form": weighted}) is True


class TestNothingBecomesAVerdictByDefault:
    def test_an_unknown_kind_is_undecided(self) -> None:
        module = _load()
        assert module.decide({"kind": "line_equation"}) is None

    def test_free_symbols_leave_it_undecided(self) -> None:
        """Un rango che dipende da un parametro non ha un valore da confrontare."""
        module = _load()
        assert (
            module.decide({"kind": "rank", "matrix": [["h", "1"], ["1", "h"]], "integer": 2})
            is None
        )

    def test_a_malformed_claim_raises_rather_than_answering(self) -> None:
        """Il chiamante conta l'eccezione come controllo fallito: un campo
        mancante non e' un'asserzione falsa."""
        module = _load()
        with pytest.raises(KeyError):
            module.decide({"kind": "rank", "matrix": [["1"]]})


class TestOnlyDisagreementsAreJudged:
    def test_the_two_disagreement_cells(self) -> None:
        module = _load()
        assert module.classify("refuted", "vera", False) == module.CAS_RIGHT
        assert module.classify("refuted", "vera", True) == module.FALSE_REFUTATION
        assert module.classify("verified", "falsa", True) == module.CAS_RIGHT
        assert module.classify("verified", "falsa", False) == module.FALSE_CERTIFICATION
        assert module.classify("refuted", "vera", None) == module.UNDECIDED

    def test_agreements_are_outside_the_question(self) -> None:
        """Se codificatore e CAS dicono la stessa cosa, qui non c'e' niente da
        decidere; e «non lo afferma» non contraddice una refutazione."""
        module = _load()
        assert module.classify("refuted", "falsa", False) is None
        assert module.classify("refuted", "non lo afferma", False) is None
        assert module.classify("verified", "vera", True) is None
        assert module.classify("abstained", "falsa", False) is None


class TestTheReport:
    def test_it_runs_end_to_end_and_prints_no_total(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        module = _load()
        claim = {"kind": "rank", "matrix": [["1", "2"], ["2", "4"]], "integer": 2}
        with (tmp_path / "claim_key.csv").open("w", newline="", encoding="utf-8") as h:
            w = csv.DictWriter(
                h,
                fieldnames=[
                    "blind_code",
                    "item_id",
                    "claim_id",
                    "kind",
                    "cas_outcome",
                    "stratum",
                    "run_dir",
                ],
            )
            w.writeheader()
            w.writerow(
                {
                    "blind_code": "C0001",
                    "item_id": "gal-p001-a",
                    "claim_id": "c1",
                    "kind": "rank",
                    "cas_outcome": "refuted",
                    "stratum": "fully_verifiable",
                    "run_dir": "x",
                }
            )
        with (tmp_path / "coding.csv").open("w", newline="", encoding="utf-8") as h:
            w = csv.DictWriter(h, fieldnames=["blind_code", "verdetto"])
            w.writeheader()
            w.writerow({"blind_code": "C0001", "verdetto": "vera"})
        claims = tmp_path / "claims_gal.csv"
        with claims.open("w", newline="", encoding="utf-8") as h:
            w = csv.DictWriter(h, fieldnames=["item_id", "claim_id", "expression"])
            w.writeheader()
            w.writerow({"item_id": "gal-p001-a", "claim_id": "c1", "expression": json.dumps(claim)})
        assert module.main([str(tmp_path), "--coding", "coding.csv", "--claims", str(claims)]) == 0
        out = capsys.readouterr().out
        assert module.CAS_RIGHT in out
        assert "Nessun totale fra strati" in out
