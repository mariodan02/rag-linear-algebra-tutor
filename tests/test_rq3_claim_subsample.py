"""Il campione umano ridotto a cio' che nessun conto chiude (D94).

Tre proprieta' tenute qui: i controlli non si sovrappongono al gruppo da
decidere e sono deterministici dato il seme; il motivo della scelta resta nella
chiave e non tocca il foglio; e un foglio gia' spuntato non si sovrascrive.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    path = REPO / "scripts" / "rq3_claim_subsample.py"
    spec = importlib.util.spec_from_file_location("rq3_claim_subsample", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TestControls:
    def test_they_are_deterministic_given_the_seed(self) -> None:
        module = _load()
        pool = [f"C{i:04d}" for i in range(1, 60)]
        assert module.controls(pool, 10, seed=7) == module.controls(
            list(reversed(pool)), 10, seed=7
        )

    def test_a_different_seed_draws_differently(self) -> None:
        module = _load()
        pool = [f"C{i:04d}" for i in range(1, 60)]
        assert module.controls(pool, 10, seed=7) != module.controls(pool, 10, seed=8)

    def test_asking_for_more_than_exist_stops(self) -> None:
        module = _load()
        with pytest.raises(SystemExit, match="servono"):
            module.controls(["C0001"], 2, seed=0)


class TestReasons:
    def test_a_misformalisation_flag_is_selected(self) -> None:
        module = _load()
        key = {"C0001": {"cas_outcome": "refuted", "item_id": "i", "claim_id": "c"}}
        coding = {"C0001": {"verdetto": "non lo afferma"}}
        assert module.reasons(key, coding, {}) == {"C0001": module.MISFORMALISED}

    def test_a_decided_disagreement_is_not_selected(self) -> None:
        """Il CAS refuta un rango sbagliato e il codificatore dice «vera»: il conto
        chiude il caso, e una persona non aggiunge niente."""
        module = _load()
        key = {"C0001": {"cas_outcome": "refuted", "item_id": "i", "claim_id": "c"}}
        coding = {"C0001": {"verdetto": "vera"}}
        claims = {
            ("i", "c"): {"expression": '{"kind":"rank","matrix":[["1","2"],["2","4"]],"integer":2}'}
        }
        assert module.reasons(key, coding, claims) == {}

    def test_an_undecided_disagreement_is_selected(self) -> None:
        module = _load()
        key = {"C0001": {"cas_outcome": "refuted", "item_id": "i", "claim_id": "c"}}
        coding = {"C0001": {"verdetto": "vera"}}
        claims = {("i", "c"): {"expression": '{"kind":"line_equation"}'}}
        assert module.reasons(key, coding, claims) == {"C0001": module.UNDECIDED}

    def test_a_failed_check_is_selected_not_skipped(self) -> None:
        """Un controllo che si rompe non e' un verdetto, e quindi resta da decidere."""
        module = _load()
        key = {"C0001": {"cas_outcome": "refuted", "item_id": "i", "claim_id": "c"}}
        coding = {"C0001": {"verdetto": "vera"}}
        claims = {("i", "c"): {"expression": '{"kind":"rank","matrix":[["1"]]}'}}
        assert module.reasons(key, coding, claims) == {"C0001": module.FAILED}


class TestItProtectsWorkAlreadyDone:
    def test_a_ticked_sheet_is_not_overwritten(self, tmp_path: Path) -> None:
        module = _load()
        (tmp_path / "claim_sheet.md").write_text(
            "## C0001\n\n- [x] l'asserzione e' vera\n", encoding="utf-8"
        )
        with pytest.raises(SystemExit, match="caselle spuntate"):
            module.main([str(tmp_path), "--coding", "x.csv", "--out", str(tmp_path)])
