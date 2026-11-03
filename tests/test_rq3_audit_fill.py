"""Una codifica in CSV riportata sul foglio, in un verso solo (D90).

`rq3_audit_result.py` legge il markdown compilato e non un CSV, perche' una
trascrizione a mano accanto al foglio produce errori indistinguibili da giudizi.
Una codifica prodotta da un programma nasce pero' in CSV, e trascriverla a mano
sarebbe proprio quell'errore --- quindi la trascrive uno script, e questi test
tengono le due proprieta' che la rendono innocua: non inventa spunte, e un
verdetto che non esiste fa fallire invece di passare.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    path = REPO / "scripts" / "rq3_audit_fill.py"
    spec = importlib.util.spec_from_file_location("rq3_audit_fill", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _sheet(*codes: str) -> str:
    blocks = []
    for code in codes:
        blocks.append(
            "\n".join(
                (
                    f"## {code}",
                    "",
                    "**Problema**",
                    "un enunciato",
                    "",
                    "- [ ] ho consultato la soluzione del libro",
                    "",
                    "- [ ] la soluzione e' corretta",
                    "- [ ] e' sbagliata; primo passo sbagliato: ______",
                    "- [ ] non so decidere",
                    "",
                    "note: ",
                    "",
                    "---",
                    "",
                )
            )
        )
    return "# foglio\n\n" + "".join(blocks)


def _row(code: str, verdict: str, step: str = "", note: str = "") -> dict[str, str]:
    return {
        "blind_code": code,
        "verdetto": verdict,
        "primo_passo_sbagliato": step,
        "libro_consultato": "si",
        "nota": note,
    }


class TestTheTicksLandWhereTheyBelong:
    def test_a_wrong_verdict_carries_its_step(self) -> None:
        module = _load()
        text, filled = module.fill(_sheet("A0001"), {"A0001": _row("A0001", "sbagliata", "4")})
        assert filled == 1
        assert "- [x] e' sbagliata; primo passo sbagliato: 4" in text

    def test_a_correct_verdict_ticks_only_its_box(self) -> None:
        module = _load()
        text, _ = module.fill(_sheet("A0001"), {"A0001": _row("A0001", "corretta")})
        assert "- [x] la soluzione e' corretta" in text
        assert "- [x] e' sbagliata" not in text
        assert "- [x] non so decidere" not in text

    def test_the_note_travels(self) -> None:
        module = _load()
        text, _ = module.fill(
            _sheet("A0001"), {"A0001": _row("A0001", "non so decidere", note="due basi diverse")}
        )
        assert "note: due basi diverse" in text


class TestItInventsNothing:
    def test_a_block_the_csv_does_not_name_stays_empty(self) -> None:
        """Un blocco vuoto non e' un «non so»: e' un blocco che nessuno ha
        codificato, e `rq3_audit_result.py` li conta a parte apposta."""
        module = _load()
        text, filled = module.fill(_sheet("A0001", "A0002"), {"A0001": _row("A0001", "corretta")})
        assert filled == 1
        second = text[text.index("## A0002") :]
        assert "[x]" not in second

    def test_an_unknown_verdict_stops_rather_than_passing(self) -> None:
        module = _load()
        with pytest.raises(SystemExit, match="fuori dai tre"):
            module.fill(_sheet("A0001"), {"A0001": _row("A0001", "quasi")})

    def test_the_result_is_readable_by_the_crossing_script(self, tmp_path: Path) -> None:
        """Il giro completo: CSV -> foglio -> codifica riletta. Se le due forme
        divergono, l'accordo fra codificatori misura un formato."""
        fill_module = _load()
        spec = importlib.util.spec_from_file_location(
            "rq3_audit_result", REPO / "scripts" / "rq3_audit_result.py"
        )
        assert spec is not None and spec.loader is not None
        result_module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = result_module
        spec.loader.exec_module(result_module)

        text, _ = fill_module.fill(
            _sheet("A0001", "A0002"),
            {
                "A0001": _row("A0001", "sbagliata", "2"),
                "A0002": _row("A0002", "non so decidere"),
            },
        )
        path = tmp_path / "filled.md"
        path.write_text(text, encoding="utf-8")
        codings, untouched = result_module.parse_sheet(path)
        assert untouched == []
        assert {c.blind_code: c.verdict for c in codings} == {
            "A0001": "sbagliata",
            "A0002": "non so decidere",
        }
        assert next(c for c in codings if c.blind_code == "A0001").first_wrong_step == "2"
        assert all(c.consulted_reference for c in codings)


class TestTheCsvShapeMatchesTheCoder:
    def test_the_columns_are_the_ones_the_model_writes(self) -> None:
        module = _load()
        spec = importlib.util.spec_from_file_location(
            "rq3_audit_model", REPO / "scripts" / "rq3_audit_model.py"
        )
        assert spec is not None and spec.loader is not None
        coder = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = coder
        spec.loader.exec_module(coder)
        _, filled = module.fill(
            _sheet("A0001"),
            {"A0001": dict.fromkeys(coder._COLUMNS, "") | _row("A0001", "corretta")},
        )
        assert filled == 1, "una riga scritta dal codificatore deve spuntare il foglio"
        assert set(coder._COLUMNS) >= {"blind_code", "verdetto", "primo_passo_sbagliato"}


def _claim_sheet(*codes: str) -> str:
    blocks = []
    for code in codes:
        blocks.append(
            "\n".join(
                (
                    f"## {code}",
                    "",
                    "**Il passo**",
                    "un passo",
                    "",
                    "- [ ] l'asserzione e' vera",
                    "- [ ] l'asserzione e' falsa",
                    "- [ ] il passo non afferma questo (la formalizzazione ha perso qualcosa)",
                    "- [ ] non so decidere",
                    "",
                    "note: ",
                    "",
                    "---",
                    "",
                )
            )
        )
    return "# foglio\n\n" + "".join(blocks)


class TestTheClaimSheet:
    """Il foglio delle asserzioni (D92): codici `C`, quattro caselle."""

    def test_a_c_code_is_a_block(self) -> None:
        """La regex che fissava la lettera `A` restituiva il foglio intatto con
        zero blocchi spuntati --- e un foglio vuoto non e' un errore, e' "nessun
        tasso"."""
        module = _load()
        _, filled = module.fill(
            _claim_sheet("C0001"), {"C0001": _row("C0001", "falsa")}, task="claim"
        )
        assert filled == 1

    def test_the_third_box_is_ticked_by_its_prefix(self) -> None:
        module = _load()
        text, _ = module.fill(
            _claim_sheet("C0001"), {"C0001": _row("C0001", "non lo afferma")}, task="claim"
        )
        assert "- [x] il passo non afferma questo (la formalizzazione" in text
        assert text.count("[x]") == 1

    def test_the_round_trip_reaches_the_claim_reader(self, tmp_path: Path) -> None:
        """CSV del codificatore -> foglio -> `rq3_claim_result.py`. Se il giro si
        rompe, il lettore vede blocchi vuoti e rifiuta di dare un tasso."""
        module = _load()
        spec = importlib.util.spec_from_file_location(
            "rq3_claim_result", REPO / "scripts" / "rq3_claim_result.py"
        )
        assert spec is not None and spec.loader is not None
        reader = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = reader
        spec.loader.exec_module(reader)

        rows = {
            "C0001": _row("C0001", "vera"),
            "C0002": _row("C0002", "falsa"),
            "C0003": _row("C0003", "non lo afferma"),
            "C0004": _row("C0004", "non so decidere"),
        }
        text, _ = module.fill(_claim_sheet(*rows), rows, task="claim")
        sheet = tmp_path / "claim_sheet.md"
        sheet.write_text(text, encoding="utf-8")
        codings, untouched = reader._audit_result().parse_sheet(sheet, reader.VERDICTS)
        assert untouched == []
        assert [c.verdict for c in codings] == [
            reader.TRUE,
            reader.FALSE,
            reader.MISFORMALISED,
            reader.UNSURE,
        ]

    def test_a_verdict_outside_the_four_stops(self) -> None:
        module = _load()
        with pytest.raises(SystemExit, match="fuori dai quattro"):
            module.fill(_claim_sheet("C0001"), {"C0001": _row("C0001", "corretta")}, task="claim")
