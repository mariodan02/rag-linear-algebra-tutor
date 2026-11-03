"""Il foglio codificato, riletto (D24).

`rq3_audit_sheet.py` scrive il foglio cieco e la chiave; questo e' l'altra meta',
e produce la cifra che chiude RQ3 --- *quando il CAS ha refutato, aveva
ragione?*. Esiste perche' quella cifra non puo' venire da un heredoc: la
convenzione del repository e' che ogni numero citato sia riprodotto da uno script
versionato, e l'incrocio fra codifica e chiave non esisteva da nessuna parte.

I test qui sotto tengono i tre rifiuti che sono decisioni e non omissioni: non
aggregare fra strati (D1), non piegare gli indecisi negli sbagliati (D2), non
riportare un tasso su una codifica parziale.
"""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    path = REPO / "scripts" / "rq3_audit_result.py"
    spec = importlib.util.spec_from_file_location("rq3_audit_result", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _block(code: str, ticked: str | None = None, step: str = "______") -> str:
    def box(label: str) -> str:
        mark = "x" if ticked is not None and label.startswith(ticked) else " "
        return f"- [{mark}] {label}"

    return "\n".join(
        [
            f"## {code}",
            "",
            "**Problema**",
            "un enunciato qualunque",
            "",
            box("ho consultato la soluzione del libro"),
            "",
            box("la soluzione e' corretta"),
            box(f"e' sbagliata; primo passo sbagliato: {step}"),
            box("non so decidere"),
            "",
            "note: ",
            "",
            "---",
            "",
        ]
    )


def _sheet(tmp_path: Path, blocks: list[str], name: str = "audit_sheet.md") -> Path:
    out = tmp_path / "audit"
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text("# foglio\n\n" + "".join(blocks), encoding="utf-8")
    return out


def _key(directory: Path, rows: list[tuple[str, str, int]]) -> None:
    with (directory / "audit_key.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["blind_code", "item_id", "stratum", "cas_refuted"])
        for code, stratum, refuted in rows:
            writer.writerow([code, f"gal-{code}", stratum, refuted])


class TestReadingTheSheet:
    def test_a_ticked_verdict_is_read(self, tmp_path: Path) -> None:
        module = _load()
        out = _sheet(tmp_path, [_block("A0001", "la soluzione e' corretta")])
        codings, untouched = module.parse_sheet(out / "audit_sheet.md")
        assert [c.verdict for c in codings] == [module.CORRECT]
        assert untouched == []

    def test_an_untouched_block_is_not_an_unsure_one(self, tmp_path: Path) -> None:
        """La distinzione che tutto il resto poggia sopra: un blocco senza
        casella spuntata non e' un giudizio incerto, e' un blocco che nessuno ha
        letto. Confonderli riporterebbe come misura l'assenza di una misura."""
        module = _load()
        out = _sheet(tmp_path, [_block("A0001"), _block("A0002", "non so decidere")])
        codings, untouched = module.parse_sheet(out / "audit_sheet.md")
        assert untouched == ["A0001"]
        assert [c.verdict for c in codings] == [module.UNSURE]

    def test_two_ticked_verdicts_are_refused(self, tmp_path: Path) -> None:
        module = _load()
        block = _block("A0001", "la soluzione e' corretta").replace(
            "- [ ] non so decidere", "- [x] non so decidere"
        )
        out = _sheet(tmp_path, [block])
        with pytest.raises(module.SheetError, match="caselle di verdetto"):
            module.parse_sheet(out / "audit_sheet.md")

    def test_the_consulted_box_is_recorded(self, tmp_path: Path) -> None:
        """§4 la mette nel foglio perche' l'effetto di aver letto la soluzione
        del libro si possa CERCARE nei dati invece che assumerlo assente."""
        module = _load()
        block = _block("A0001", "la soluzione e' corretta").replace(
            "- [ ] ho consultato", "- [x] ho consultato"
        )
        out = _sheet(tmp_path, [block])
        codings, _ = module.parse_sheet(out / "audit_sheet.md")
        assert codings[0].consulted_reference is True

    def test_the_first_wrong_step_survives(self, tmp_path: Path) -> None:
        module = _load()
        out = _sheet(tmp_path, [_block("A0001", "e' sbagliata", step="7")])
        codings, _ = module.parse_sheet(out / "audit_sheet.md")
        assert codings[0].first_wrong_step == "7"

    def test_a_blank_step_placeholder_is_not_a_step(self, tmp_path: Path) -> None:
        """Il foglio stampa `______` come segnaposto. Leggerlo come risposta
        farebbe di una casella non compilata un dato."""
        module = _load()
        out = _sheet(tmp_path, [_block("A0001", "e' sbagliata")])
        codings, _ = module.parse_sheet(out / "audit_sheet.md")
        assert codings[0].first_wrong_step == ""


class TestCrossingWithTheKey:
    def test_the_table_is_per_stratum_and_never_summed(self, tmp_path: Path) -> None:
        module = _load()
        out = _sheet(
            tmp_path,
            [
                _block("A0001", "e' sbagliata"),
                _block("A0002", "la soluzione e' corretta"),
            ],
        )
        _key(out, [("A0001", "fully_verifiable", 2), ("A0002", "partially_verifiable", 1)])
        codings, _ = module.parse_sheet(out / "audit_sheet.md")
        tables = module.cross(codings, module.read_key(out / "audit_key.csv"))
        assert set(tables) == {"fully_verifiable", "partially_verifiable"}
        assert tables["fully_verifiable"][("refutata", module.WRONG)] == 1
        assert tables["partially_verifiable"][("refutata", module.CORRECT)] == 1

    def test_a_code_absent_from_the_key_raises(self, tmp_path: Path) -> None:
        """Foglio e chiave di generazioni diverse darebbero un accostamento
        casuale, e ogni riga sarebbe plausibile."""
        module = _load()
        out = _sheet(tmp_path, [_block("A0001", "e' sbagliata")])
        _key(out, [("A0002", "fully_verifiable", 1)])
        codings, _ = module.parse_sheet(out / "audit_sheet.md")
        with pytest.raises(module.SheetError, match="non e' nella chiave"):
            module.cross(codings, module.read_key(out / "audit_key.csv"))

    def test_the_unsure_column_stays_out_of_the_rate(self, tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
        """D2, sulla codifica umana come sulle astensioni del CAS: il
        denominatore del tasso conta le DECISE."""
        module = _load()
        out = _sheet(
            tmp_path,
            [
                _block("A0001", "e' sbagliata"),
                _block("A0002", "non so decidere"),
            ],
        )
        _key(out, [("A0001", "fully_verifiable", 1), ("A0002", "fully_verifiable", 1)])
        codings, untouched = module.parse_sheet(out / "audit_sheet.md")
        tables = module.cross(codings, module.read_key(out / "audit_key.csv"))
        module.report(tables, untouched, len(codings))
        printed = capsys.readouterr().out
        assert "1/1" in printed, "l'indeciso e' finito nel denominatore"


class TestTheDoubleCoding:
    def test_agreement_counts_only_shared_blocks(self, tmp_path: Path) -> None:
        module = _load()
        first_dir = _sheet(
            tmp_path / "a",
            [_block("A0001", "e' sbagliata"), _block("A0002", "la soluzione e' corretta")],
        )
        second_dir = _sheet(tmp_path / "b", [_block("A0001", "e' sbagliata")])
        first, _ = module.parse_sheet(first_dir / "audit_sheet.md")
        second, _ = module.parse_sheet(second_dir / "audit_sheet.md")
        same, shared, disagreed = module.agreement(first, second)
        assert (same, shared, disagreed) == (1, 1, [])

    def test_a_disagreement_is_named_and_not_only_counted(self, tmp_path: Path) -> None:
        """La percentuale su 25 item dice poco; i codici discordi si guardano
        uno per uno, ed e' per questo che tornano."""
        module = _load()
        first_dir = _sheet(tmp_path / "a", [_block("A0001", "e' sbagliata")])
        second_dir = _sheet(tmp_path / "b", [_block("A0001", "la soluzione e' corretta")])
        first, _ = module.parse_sheet(first_dir / "audit_sheet.md")
        second, _ = module.parse_sheet(second_dir / "audit_sheet.md")
        same, shared, disagreed = module.agreement(first, second)
        assert (same, shared, disagreed) == (0, 1, ["A0001"])
