"""D145: the blind reading of RQ2's discordant items is counted the way it says.

The key says which of A and B is the loop; the coder never sees it. A swapped
side, or a lenient mark read where it should not be, would move the two cells the
paired test reads, so both are pinned on hand-built rows.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

REPO = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    path = REPO / "scripts" / "rq2_discordant.py"
    spec = importlib.util.spec_from_file_location("rq2_discordant", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rq2_discordant = _load()


def _key(code: str, a: str, sound: str) -> dict[str, str]:
    other = "controllo" if a == "ciclo" else "ciclo"
    return {"codice": code, "A": a, "B": other, "validatore_corretta_solo_in": sound}


def _answer(correct: str, note: str = "") -> dict[str, str]:
    return {"corretta": correct, "note": note}


def test_the_key_decides_which_side_is_the_loop() -> None:
    key = [_key("C1", "ciclo", "ciclo"), _key("C2", "controllo", "ciclo")]
    coding = {
        ("C1", "A"): _answer("sì"),
        ("C1", "B"): _answer("no"),
        ("C2", "A"): _answer("sì"),
        ("C2", "B"): _answer("no"),
    }
    cells = rq2_discordant.tally(key, coding, lenient=False)
    assert (cells["loop_only"], cells["control_only"]) == (1, 1)
    assert cells["agree"] == 1  # C2: the validator picked the loop, the coder the control


def test_a_self_corrected_solution_counts_only_in_the_lenient_reading() -> None:
    key = [_key("C1", "ciclo", "controllo")]
    coding = {
        ("C1", "A"): _answer("no", "[autocorretto] si corregge al passo 5"),
        ("C1", "B"): _answer("no"),
    }
    assert rq2_discordant.tally(key, coding, lenient=False)["neither"] == 1
    assert rq2_discordant.tally(key, coding, lenient=True)["loop_only"] == 1


def test_the_exact_test_is_symmetric_and_bounded() -> None:
    assert rq2_discordant.mcnemar_exact(12, 7) == rq2_discordant.mcnemar_exact(7, 12)
    assert rq2_discordant.mcnemar_exact(0, 0) == 1.0
    assert rq2_discordant.mcnemar_exact(5, 5) == 1.0
