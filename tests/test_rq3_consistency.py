"""La stessa domanda posta due volte nello stesso problema (D78).

L'eval set GAL regala una misura test-retest che nessuno ha progettato: un
problema del libro ha piu' sotto-domande sullo stesso oggetto, ognuna diventa un
item scorato a se' con la sua chiamata al modello, e quando due chiedono la
stessa cosa le due risposte si confrontano fra loro senza riferimento e senza
persone. Questi test tengono la misura onesta nei tre punti in cui puo' mentire.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from linalg_rag.types import ClaimKind  # noqa: E402


def _load() -> ModuleType:
    """Il MODULO, non piu' lo script.

    Il calcolo e' stato estratto in `linalg_rag.evaluation.consistency` perche'
    dentro il `main` dello script nessun altro poteva chiamarlo --- e la cifra
    finiva nel capitolo dichiarata non verificabile per mancanza di una tabella.
    Questi test seguono il calcolo dove e' andato; `_script()` sotto tiene la
    riga di comando, che resta la strada che una persona percorre.
    """
    import linalg_rag.evaluation.consistency as module

    return module


def _script() -> ModuleType:
    path = REPO / "scripts" / "rq3_consistency.py"
    spec = importlib.util.spec_from_file_location("rq3_consistency", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _determinant(item_id: str, matrix: list[list[str]], value: str) -> dict[str, str]:
    claim = {
        "kind": "determinant_value",
        "field": "QQ",
        "symbols": [{"name": "h", "type": "scalar"}],
        "matrix": matrix,
        "scalar": value,
    }
    return {
        "item_id": item_id,
        "step_index": "1",
        "kind": "determinant_value",
        "expression": json.dumps(claim),
        "outcome": "verified",
    }


M = [["h", "0"], ["1", "1"]]


def _write(tmp_path: Path, rows: list[dict[str, str]]) -> Path:
    out = tmp_path / "run"
    out.mkdir()
    with (out / "claims_gal.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, ["item_id", "step_index", "kind", "expression", "outcome"])
        writer.writeheader()
        writer.writerows(rows)
    return out


class TestTheComparisonIsSemantic:
    """Chiesto al CAS, mai per stringa.

    Su un confronto testuale due discordanze su quindici erano spaziatura ---
    `"h*(1-h)"` contro `"h*(1 - h)"` --- cioe' il 13% del risultato era il modo
    di scrivere e non il calcolo.
    """

    def test_the_same_value_spelled_differently_agrees(self, tmp_path: Path) -> None:
        module = _load()
        rows = [
            _determinant("gal-p001-a", M, "h*(1-h)"),
            _determinant("gal-p001-b", M, "h*(1 - h)"),
        ]
        run = _write(tmp_path, rows)
        assert _script().main([str(run)]) == 0
        groups = module.group(list(csv.DictReader((run / "claims_gal.csv").open())))
        answers = next(iter(groups.values()))
        payloads = sorted({a.payload for a in answers})
        assert len(payloads) == 2, "il caso non e' quello previsto"
        assert module._same(payloads[0], payloads[1], ClaimKind.DETERMINANT_VALUE, None) is True

    def test_a_real_disagreement_is_caught(self) -> None:
        """La falsificazione: il confronto semantico non deve dire di si' a
        tutto, o il tasso sarebbe zero per costruzione."""
        module = _load()
        assert module._same('"h - 2"', '"(h-1)**2"', ClaimKind.DETERMINANT_VALUE, None) is False


class TestWhatIsNotARepetition:
    def test_two_steps_of_one_item_are_not_two_answers(self, tmp_path: Path) -> None:
        """Una derivazione puo' asserire una cosa al passo 3 e un'altra al passo
        7 senza contraddirsi. Contarle come due risposte alla stessa domanda
        farebbe passare il procedere di un conto per un'incoerenza."""
        module = _load()
        first = _determinant("gal-p001-a", M, "h - 2")
        second = _determinant("gal-p001-a", M, "h*(1-h)")
        second["step_index"] = "7"
        rows = [first, second, _determinant("gal-p001-b", M, "h - 2")]
        run = _write(tmp_path, rows)
        groups = module.group(list(csv.DictReader((run / "claims_gal.csv").open())))
        answers = next(iter(groups.values()))
        items = {a.item_id for a in answers}
        assert len(answers) != len(items), "il caso piantato non ha il piu' passi in un item"

    def test_one_item_alone_is_not_a_repetition(self, tmp_path: Path) -> None:
        run = _write(tmp_path, [_determinant("gal-p001-a", M, "h - 2")])
        # Nessuna domanda ripetuta: rifiuta invece di stampare un tasso su zero.
        # Il rifiuto sta nello SCRIPT e non nel modulo, perche' e' una decisione
        # su cosa stampare: `measure` risponde onestamente «zero ripetute», ed
        # e' chi riporta a non dover dividere per quello.
        try:
            _script().main([str(run)])
        except SystemExit as exc:
            assert "nessuna domanda" in str(exc)
        else:  # pragma: no cover
            raise AssertionError("una sola risposta non e' una ripetizione")


class TestTheKindsAreDeclared:
    def test_row_equivalence_is_excluded(self) -> None:
        """Ha un riferimento e NON una risposta unica: due sotto-domande possono
        ridurre la stessa matrice a due forme intermedie diverse ed essere
        entrambe corrette. Includerlo alzava il tasso di dieci punti contando
        una liberta' legittima come contraddizione."""
        module = _load()
        assert ClaimKind.ROW_EQUIVALENCE not in module.DETERMINATE_KINDS

    def test_the_property_claims_are_excluded(self) -> None:
        module = _load()
        for kind in (ClaimKind.BASIS, ClaimKind.EIGENVECTORS, ClaimKind.SPANS):
            assert kind not in module.DETERMINATE_KINDS

    def test_every_declared_kind_has_an_answer_operand(self) -> None:
        """Senza `ANSWER_OPERAND` (D28) non c'e' modo di separare la domanda
        dalla risposta, quindi un tipo dichiarato qui e privo di quello sarebbe
        contato in silenzio come mai ripetuto."""
        module = _load()
        from linalg_rag.verification.schema import ANSWER_OPERAND

        for kind in module.DETERMINATE_KINDS:
            assert ANSWER_OPERAND.get(kind) is not None, kind


class TestTheSubQuestionSplit:
    def test_the_trailing_letter_is_the_sub_question(self) -> None:
        module = _load()
        assert module.problem_of("gal-p037-b") == "gal-p037"
        assert module.problem_of("gal-p037") == "gal-p037"
