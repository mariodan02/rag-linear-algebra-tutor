"""Le due letture di `unsupported_claim_kind`, tenute separate.

La stessa etichetta arriva al CSV da due posti --- un tipo senza handler, e un
handler che declina la forma del claim --- e implicano lavori diversi: il primo
si toglie allargando la grammatica, il secondo no (D85). Questi test tengono la
distinzione ancorata al **dispatch** e non al testo del `detail`, e i due
rifiuti dello script: nessun totale fra strati (D1), nessun tasso.
"""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

REPO = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    path = REPO / "scripts" / "rq3_abstentions.py"
    spec = importlib.util.spec_from_file_location("rq3_abstentions", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_CLAIM_COLUMNS = (
    "item_id",
    "step_index",
    "claim_id",
    "kind",
    "outcome",
    "abstention_reason",
    "detail",
)


def _claim(item_id: str, kind: str, reason: str, outcome: str = "abstained") -> dict[str, str]:
    return {
        "item_id": item_id,
        "step_index": "1",
        "claim_id": f"{item_id}-{kind}",
        "kind": kind,
        "outcome": outcome,
        "abstention_reason": reason,
        "detail": "",
    }


def _run_dir(tmp_path: Path, claims: list[dict[str, str]], strata: dict[str, str]) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    with (run / "claims_gal.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(_CLAIM_COLUMNS))
        writer.writeheader()
        writer.writerows(claims)
    with (run / "correctness_gal.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["item_id", "stratum", "instrument"])
        writer.writeheader()
        for item_id, stratum in strata.items():
            writer.writerow({"item_id": item_id, "stratum": stratum, "instrument": "cas"})
    return run


class TestTheAmbiguousLabelIsSplit:
    def test_a_dispatched_kind_reads_as_a_decline(self) -> None:
        """`equation_equivalence` HAS a handler: la sua astensione non e' un
        buco di grammatica, ed e' la lettura che la corsa GAL rende necessaria
        (51 righe, tutte di questo tipo)."""
        module = _load()
        assert module.reading_of("equation_equivalence") == module.DECLINED

    def test_a_kind_without_a_handler_reads_as_a_hole(self) -> None:
        module = _load()
        assert module.reading_of("other") == module.NO_HANDLER

    def test_a_kind_the_enum_does_not_know_reads_as_a_hole(self) -> None:
        """Una corsa vecchia puo' portare un nome che l'enum non ha piu': non ha
        handler per definizione, e leggerlo come un declino direbbe che lo
        strumento ha risposto quando non esisteva."""
        module = _load()
        assert module.reading_of("un_tipo_mai_esistito") == module.NO_HANDLER

    def test_the_split_is_asked_of_the_dispatch_not_of_the_detail(self) -> None:
        """Il `detail` e' prosa scritta dal check: ancorarcisi renderebbe la
        lettura fragile a una riformulazione del messaggio."""
        source = (REPO / "scripts" / "rq3_abstentions.py").read_text(encoding="utf-8")
        assert "supported_claim_kinds" in source
        assert 'row["detail"]' not in source


class TestTheTwoRefusals:
    def test_no_row_spans_two_strata(self, tmp_path: Path) -> None:
        module = _load()
        claims = [
            _claim("i1", "equation_equivalence", "unsupported_claim_kind"),
            _claim("i2", "equality", "unparseable"),
        ]
        table = module.decompose(claims, {"i1": "fully_verifiable", "i2": "partially_verifiable"})
        assert set(table) == {"fully_verifiable", "partially_verifiable"}
        assert "totale" not in "".join(table)

    def test_a_claim_whose_item_has_no_stratum_is_kept_apart(self, tmp_path: Path) -> None:
        """Senza strato non c'e' riga (D1): metterlo in uno strato qualunque
        sarebbe un totale fra strati travestito, e scartarlo lo renderebbe
        invisibile."""
        module = _load()
        table = module.decompose([_claim("ignoto", "equality", "unparseable")], {})
        assert table["senza strato"]["unparseable"] == 1

    def test_only_abstentions_are_counted(self) -> None:
        module = _load()
        claims = [
            _claim("i1", "rank", "", outcome="verified"),
            _claim("i1", "equality", "unparseable"),
        ]
        table = module.decompose(claims, {"i1": "fully_verifiable"})
        assert sum(table["fully_verifiable"].values()) == 1


class TestItReadsARunDirectory:
    def test_end_to_end_on_a_synthetic_run(self, tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
        module = _load()
        claims = [
            _claim("i1", "equation_equivalence", "unsupported_claim_kind"),
            _claim("i1", "equality", "undecidable"),
        ]
        run = _run_dir(tmp_path, claims, {"i1": "fully_verifiable"})
        assert module.main([str(run)]) == 0
        out = capsys.readouterr().out
        assert module.DECLINED in out
        assert "equation_equivalence" in out

    def test_a_directory_with_two_legs_is_refused(self, tmp_path: Path) -> None:
        """Due gambe in una directory sono due corse: sommarle e' esattamente
        l'aggregazione che questo script rifiuta."""
        module = _load()
        run = _run_dir(tmp_path, [], {})
        (run / "claims_umath.csv").write_text("item_id\n", encoding="utf-8")
        try:
            module.main([str(run)])
        except SystemExit as exc:
            assert "esattamente uno" in str(exc)
        else:  # pragma: no cover
            raise AssertionError("due file `claims_*.csv` devono essere rifiutati")
