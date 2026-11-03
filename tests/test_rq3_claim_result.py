"""Il foglio delle asserzioni riletto, e le tre categorie che ne escono (D92).

Il lettore del foglio a livello di soluzione risponde a un'altra domanda: la',
un tasso di accordo con il CAS misura quanto spesso un passo falso cambia la
risposta finale. Qui si classifica **la refutazione**, ed e' la terza categoria
--- il claim travisa il passo --- a portare il risultato che l'altro foglio non
poteva registrare.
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
    path = REPO / "scripts" / "rq3_claim_result.py"
    spec = importlib.util.spec_from_file_location("rq3_claim_result", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _block(code: str, ticked: str | None = None, note: str = "") -> str:
    boxes = (
        "l'asserzione e' vera",
        "l'asserzione e' falsa",
        "il passo non afferma questo (la formalizzazione ha perso qualcosa)",
        "non so decidere",
    )
    lines = [f"## {code}", "", "**Problema**", "un enunciato", "", "**Il passo**", "un passo", ""]
    for label in boxes:
        mark = "x" if ticked is not None and label.startswith(ticked) else " "
        lines.append(f"- [{mark}] {label}")
    lines += ["", f"note: {note}", "", "---", ""]
    return "\n".join(lines)


def _sheet(tmp_path: Path, *blocks: str) -> Path:
    path = tmp_path / "claim_sheet.md"
    path.write_text("# foglio\n\n" + "".join(blocks), encoding="utf-8")
    return path


def _key(tmp_path: Path, rows: list[dict[str, str]]) -> Path:
    path = tmp_path / "claim_key.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["blind_code", "cas_outcome", "stratum"])
        writer.writeheader()
        writer.writerows(rows)
    return path


class TestTheFourBoxesAreRead:
    def test_each_box_maps_to_its_category(self, tmp_path: Path) -> None:
        module = _load()
        audit = module._audit_result()
        sheet = _sheet(
            tmp_path,
            _block("C0001", "l'asserzione e' vera"),
            _block("C0002", "l'asserzione e' falsa"),
            _block("C0003", "il passo non afferma questo"),
            _block("C0004", "non so decidere"),
        )
        codings, untouched = audit.parse_sheet(sheet, module.VERDICTS)
        assert untouched == []
        assert [c.verdict for c in codings] == [
            module.TRUE,
            module.FALSE,
            module.MISFORMALISED,
            module.UNSURE,
        ]

    def test_the_instructors_copy_says_other_and_means_the_same_box(self, tmp_path: Path) -> None:
        """Her sheet's fourth box reads «altro», the author's «non so decidere».

        The rename was made because «non so decidere» reads as «I can't do it» to
        the person who teaches the course. If the reader knew only one wording,
        her sheet would come back as fourteen untouched blocks --- which looks
        like a sheet nobody filled, not like a vocabulary that moved.
        """
        module = _load()
        audit = module._audit_result()
        block = _block("C0001").replace("- [ ] non so decidere", "- [x] altro")
        codings, untouched = audit.parse_sheet(_sheet(tmp_path, block), module.VERDICTS)
        assert untouched == []
        assert [c.verdict for c in codings] == [module.UNSURE]

    def test_two_ticked_boxes_are_refused(self, tmp_path: Path) -> None:
        """Due verdetti non sono un verdetto incerto."""
        module = _load()
        audit = module._audit_result()
        block = _block("C0001", "l'asserzione e' vera").replace(
            "- [ ] l'asserzione e' falsa", "- [x] l'asserzione e' falsa"
        )
        with pytest.raises(audit.SheetError, match="caselle di verdetto"):
            audit.parse_sheet(_sheet(tmp_path, block), module.VERDICTS)

    def test_the_solution_level_vocabulary_does_not_read_this_sheet(self, tmp_path: Path) -> None:
        """La ragione per cui il lettore e' un secondo script: con il vocabolario
        vecchio ogni blocco risulterebbe non codificato tranne «non so decidere»,
        e un foglio compilato passerebbe per un foglio vuoto."""
        module = _load()
        audit = module._audit_result()
        sheet = _sheet(tmp_path, _block("C0001", "l'asserzione e' falsa"))
        _, untouched = audit.parse_sheet(sheet)
        assert untouched == ["C0001"]


class TestTheCensusAndTheControlsStayApart:
    def test_a_refuted_assertion_lands_in_the_census(self, tmp_path: Path) -> None:
        module = _load()
        audit = module._audit_result()
        codings, _ = audit.parse_sheet(
            _sheet(tmp_path, _block("C0001", "l'asserzione e' falsa")), module.VERDICTS
        )
        refuted, controls, unknown = module.cross(
            codings,
            {
                "C0001": {
                    "blind_code": "C0001",
                    "cas_outcome": "refuted",
                    "stratum": "fully_verifiable",
                }
            },
        )
        assert refuted["fully_verifiable"][module.FALSE] == 1
        assert not controls
        assert unknown == []

    def test_a_control_never_enters_the_conditional_rate(self, tmp_path: Path) -> None:
        """Su un'asserzione non refutata la domanda e' un'altra --- il CAS ha
        lasciato passare qualcosa? --- e sommarle darebbe un numero che non
        risponde a nessuna delle due."""
        module = _load()
        audit = module._audit_result()
        codings, _ = audit.parse_sheet(
            _sheet(tmp_path, _block("C0001", "l'asserzione e' falsa")), module.VERDICTS
        )
        refuted, controls, _ = module.cross(
            codings,
            {
                "C0001": {
                    "blind_code": "C0001",
                    "cas_outcome": "verified",
                    "stratum": "fully_verifiable",
                }
            },
        )
        assert not refuted
        assert controls["fully_verifiable"][module.FALSE] == 1

    def test_a_code_the_key_does_not_know_is_named(self, tmp_path: Path) -> None:
        module = _load()
        audit = module._audit_result()
        codings, _ = audit.parse_sheet(
            _sheet(tmp_path, _block("C0001", "l'asserzione e' vera")), module.VERDICTS
        )
        _, _, unknown = module.cross(codings, {})
        assert unknown == ["C0001"]


class TestTheRefusals:
    def test_no_rate_on_a_partial_coding(self, tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
        module = _load()
        _sheet(tmp_path, _block("C0001", "l'asserzione e' falsa"), _block("C0002"))
        _key(
            tmp_path,
            [{"blind_code": "C0001", "cas_outcome": "refuted", "stratum": "fully_verifiable"}],
        )
        assert module.main([str(tmp_path)]) == 0
        out = capsys.readouterr().out
        assert "ancora vuoti          1" in out
        assert "%" not in out

    def test_no_total_across_strata(self, tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
        module = _load()
        _sheet(
            tmp_path,
            _block("C0001", "l'asserzione e' falsa"),
            _block("C0002", "l'asserzione e' falsa"),
        )
        _key(
            tmp_path,
            [
                {"blind_code": "C0001", "cas_outcome": "refuted", "stratum": "fully_verifiable"},
                {
                    "blind_code": "C0002",
                    "cas_outcome": "refuted",
                    "stratum": "partially_verifiable",
                },
            ],
        )
        module.main([str(tmp_path)])
        out = capsys.readouterr().out
        assert "2/2" not in out, "una cifra che spanna due strati non ha interpretazione (D1)"
        assert "1/1 (100%" in out

    def test_the_unsure_stay_out_of_the_rate(self, tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
        module = _load()
        _sheet(
            tmp_path,
            _block("C0001", "l'asserzione e' falsa"),
            _block("C0002", "non so decidere"),
        )
        _key(
            tmp_path,
            [
                {"blind_code": "C0001", "cas_outcome": "refuted", "stratum": "fully_verifiable"},
                {"blind_code": "C0002", "cas_outcome": "refuted", "stratum": "fully_verifiable"},
            ],
        )
        module.main([str(tmp_path)])
        out = capsys.readouterr().out
        assert "1/1" in out, "l'indeciso non entra nel denominatore (D2)"

    def test_a_missed_refutation_is_called_out(self, tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
        module = _load()
        _sheet(tmp_path, _block("C0001", "l'asserzione e' falsa"))
        _key(
            tmp_path,
            [{"blind_code": "C0001", "cas_outcome": "verified", "stratum": "fully_verifiable"}],
        )
        module.main([str(tmp_path)])
        assert "REFUTAZIONE MANCATA" in capsys.readouterr().out


class TestTwoCodingsAreComparedOnTheSameAssertions:
    """Il confronto fra due codifiche, e la guardia che lo rende un confronto."""

    def test_the_same_code_on_two_assertions_is_caught(self) -> None:
        """E' successo: il primo foglio umano e il censimento non avevano un
        solo codice che indicasse la stessa asserzione."""
        module = _load()
        first = {"C0001": {"item_id": "gal-p001-a", "claim_id": "c1"}}
        second = {"C0001": {"item_id": "gal-p009-b", "claim_id": "c7"}}
        assert module.same_assertions(first, second) == ["C0001"]

    def test_matching_keys_pass(self) -> None:
        module = _load()
        row = {"item_id": "gal-p001-a", "claim_id": "c1"}
        assert module.same_assertions({"C0001": row}, {"C0001": dict(row)}) == []

    def test_a_mismatched_second_directory_stops_the_run(self, tmp_path: Path) -> None:
        module = _load()
        first, second = tmp_path / "a", tmp_path / "b"
        for directory, item in ((first, "gal-p001-a"), (second, "gal-p009-b")):
            directory.mkdir()
            (directory / "claim_sheet.md").write_text(
                "# f\n\n" + _block("C0001", "l'asserzione e' falsa"), encoding="utf-8"
            )
            with (directory / "claim_key.csv").open("w", encoding="utf-8", newline="") as h:
                w = csv.DictWriter(
                    h, fieldnames=["blind_code", "item_id", "claim_id", "cas_outcome", "stratum"]
                )
                w.writeheader()
                w.writerow(
                    {
                        "blind_code": "C0001",
                        "item_id": item,
                        "claim_id": "c1",
                        "cas_outcome": "refuted",
                        "stratum": "fully_verifiable",
                    }
                )
        with pytest.raises(SystemExit, match="asserzioni diverse"):
            module.main([str(first), "--second", str(second)])

    def test_agreement_counts_only_blocks_coded_in_both(self, tmp_path: Path) -> None:
        module = _load()
        audit = module._audit_result()
        mine, _ = audit.parse_sheet(
            _sheet(
                tmp_path,
                _block("C0001", "l'asserzione e' falsa"),
                _block("C0002", "l'asserzione e' vera"),
            ),
            module.VERDICTS,
        )
        other_dir = tmp_path / "o"
        other_dir.mkdir()
        theirs, _ = audit.parse_sheet(
            _sheet(other_dir, _block("C0001", "l'asserzione e' vera")), module.VERDICTS
        )
        same, shared, disagreed = module.agreement(mine, theirs)
        assert (same, shared, disagreed) == (0, 1, ["C0001"])


class TestTheSecondSheetIsTheFilledOne:
    """Nel censimento il foglio bianco e quello compilato sono due file diversi."""

    def _dirs(self, tmp_path: Path) -> tuple[Path, Path]:
        mine, census = tmp_path / "mine", tmp_path / "census"
        for directory in (mine, census):
            directory.mkdir()
            with (directory / "claim_key.csv").open("w", encoding="utf-8", newline="") as h:
                w = csv.DictWriter(
                    h, fieldnames=["blind_code", "item_id", "claim_id", "cas_outcome", "stratum"]
                )
                w.writeheader()
                w.writerow(
                    {
                        "blind_code": "C0001",
                        "item_id": "gal-p001-a",
                        "claim_id": "c1",
                        "cas_outcome": "refuted",
                        "stratum": "fully_verifiable",
                    }
                )
        (mine / "claim_sheet.md").write_text(
            "# f\n\n" + _block("C0001", "l'asserzione e' falsa"), encoding="utf-8"
        )
        (census / "claim_sheet.md").write_text("# f\n\n" + _block("C0001"), encoding="utf-8")
        (census / "foglio_modello_claim.md").write_text(
            "# f\n\n" + _block("C0001", "l'asserzione e' vera"), encoding="utf-8"
        )
        return mine, census

    def test_a_blank_second_sheet_stops_with_the_reason(self, tmp_path: Path) -> None:
        """La trappola delle istruzioni: confrontare con il censimento bianco."""
        module = _load()
        mine, census = self._dirs(tmp_path)
        with pytest.raises(SystemExit, match="foglio bianco"):
            module.main([str(mine), "--second", str(census)])

    def test_the_filled_sheet_is_named_explicitly(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        module = _load()
        mine, census = self._dirs(tmp_path)
        module.main(
            [str(mine), "--second", str(census), "--second-sheet", "foglio_modello_claim.md"]
        )
        out = capsys.readouterr().out
        assert "accordo grezzo  0/1" in out
        assert "C0001" in out
