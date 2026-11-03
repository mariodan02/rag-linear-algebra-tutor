"""Il foglio d'audit a livello di asserzione (D92).

Il foglio a livello di soluzione chiede *e' corretta?*, e il CAS non ha
risposto a quella domanda: ha refutato **un claim**. I test qui tengono le tre
proprieta' che rendono questo foglio una risposta alla domanda giusta --- e' cieco,
mostra l'asserzione senza interpretarla, e ha la quarta casella che distingue
«il passo e' sbagliato» da «la formalizzazione ha perso qualcosa».
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    path = REPO / "scripts" / "rq3_claim_sheet.py"
    spec = importlib.util.spec_from_file_location("rq3_claim_sheet", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _claim(item: str, outcome: str, index: str = "1") -> dict[str, str]:
    return {
        "item_id": item,
        "step_index": index,
        "claim_id": f"{item}-{index}",
        "kind": "determinant_value",
        "expression": '{"kind":"determinant_value","matrix":[["1","2"],["3","4"]],"scalar":"0"}',
        "statement": "il determinante vale 0",
        "outcome": outcome,
    }


class TestTheBlockAsksAboutTheAssertion:
    def test_the_four_boxes_are_there(self) -> None:
        module = _load()
        text = "\n".join(module.block("C0001", "un enunciato", "un passo", "{}"))
        assert "- [ ] l'asserzione e' vera" in text
        assert "- [ ] l'asserzione e' falsa" in text
        assert "- [ ] il passo non afferma questo" in text
        assert "- [ ] non so decidere" in text

    def test_the_third_box_exists_because_the_run_needs_it(self) -> None:
        """Un claim puo' essere falso mentre il passo e' vero: la corsa
        definitiva contiene una forma pesata dichiarata come identita' e un
        coseno con il segno della convenzione sbagliata. Senza questa casella
        quei casi si registrano come «passo sbagliato», che e' falso."""
        module = _load()
        text = "\n".join(module.block("C0001", "p", "s", "{}"))
        assert "la formalizzazione ha perso qualcosa" in text

    def test_the_problem_is_shown_whole(self) -> None:
        """L'enunciato definisce le convenzioni --- un prodotto scalare pesato,
        per esempio --- da cui dipende la verita' dell'asserzione."""
        module = _load()
        text = "\n".join(module.block("C0001", "PRODOTTO PESATO", "s", "{}"))
        assert "PRODOTTO PESATO" in text


class TestItIsBlind:
    def test_no_verdict_reaches_the_block(self) -> None:
        module = _load()
        text = "\n".join(module.block("C0001", "p", "s", "{}")).lower()
        for leak in ("refut", "verified", "abstain", "outcome"):
            assert leak not in text, leak

    def test_the_census_carries_controls(self) -> None:
        """Un foglio di soli refutati si capisce dal primo blocco."""
        module = _load()
        claims = [_claim("i1", "refuted"), _claim("i2", "verified"), _claim("i3", "abstained")]
        chosen = module.select(claims, seed=0, limit=2, all_refuted=True)
        assert {c["outcome"] for c in chosen} == {"refuted", "verified", "abstained"}

    def test_a_census_with_no_controls_is_refused(self) -> None:
        module = _load()
        with pytest.raises(SystemExit, match="cieco"):
            module.select([_claim("i1", "refuted")], seed=0, limit=0, all_refuted=True)


class TestTheAssertionIsShownAndNotInterpreted:
    def test_the_operands_are_rendered_verbatim(self) -> None:
        """Tradurre trentacinque tipi in prosa vuol dire scrivere trentacinque
        traduzioni, e una sbagliata mette in bocca al modello un'asserzione che
        non ha fatto --- l'errore che questo foglio esiste per trovare."""
        module = _load()
        rendered = "\n".join(
            module.render_claim('{"kind":"inner_product_value","scalar":"15","form":[["1"]]}')
        )
        assert "tipo: inner_product_value" in rendered
        assert '"15"' in rendered
        assert "prodotto scalare" not in rendered.lower()

    def test_an_unparseable_expression_is_shown_as_it_is(self) -> None:
        module = _load()
        rendered = "\n".join(module.render_claim("non json"))
        assert "non json" in rendered

    def test_the_declared_form_is_visible(self) -> None:
        """Il caso che ha motivato il foglio: il passo usa un prodotto pesato e
        il claim dichiara l'identita'. Se `form` non si vede, chi codifica non
        puo' accorgersene."""
        module = _load()
        rendered = "\n".join(
            module.render_claim(
                '{"kind":"inner_product_value","vectors":[["1"],["2"]],'
                '"form":[["1","0","0"],["0","1","0"],["0","0","1"]],"scalar":"15"}'
            )
        )
        assert "form:" in rendered
