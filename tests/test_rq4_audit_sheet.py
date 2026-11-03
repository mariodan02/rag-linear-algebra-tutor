"""Il foglio cieco di RQ4 non mostra ciò che l'audit deve verificare."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def _sheet() -> Any:
    spec = importlib.util.spec_from_file_location(
        "rq4_audit_sheet", ROOT / "scripts" / "rq4_audit_sheet.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _payload(item_id: str, *, sound: bool) -> dict[str, Any]:
    return {
        "result": {"item_id": item_id, "judge_sound": sound, "derivation_outcome": "refuted"},
        "steps": [{"step_index": 0, "statement": "det(A) = 0"}],
    }


class TestTheBlock:
    def test_it_carries_no_verdict_and_no_arm(self) -> None:
        module = _sheet()
        text = "\n".join(
            module.latex_block(
                "R001", "Calcola det(A).", [{"step_index": 0, "statement": "det(A) = 0"}]
            )
        )
        # As whole words: `rag` is also inside `\\raggedright`, which is layout.
        for forbidden in ("judge", "giudice", "CAS", "refuted", "long_context", "rag"):
            assert not re.search(rf"\\b{forbidden}\\b", text), forbidden
        assert "primo passo errato" in text

    def test_the_authoring_noise_is_stripped(self) -> None:
        module = _sheet()
        source = "%TCIMACRO{\\U{211d} }%\n%BeginExpansion\n\\mathbb{R}\n%EndExpansion\n^{3}$"
        assert module.readable(source) == "\\mathbb{R}\n^{3}$"

    def test_the_mathematics_is_untouched(self) -> None:
        """The formulas' TeX is kept as written; only a display block's delimiters
        change, from `equation*` to `$$`, so a Markdown reader can render it
        (`tests/test_audit_sheet_readability.py` holds the rest of the cleaning)."""
        module = _sheet()
        source = "$f(x) = x^{2} \\% 3$\n\\begin{equation*}A = B\\end{equation*}"
        cleaned = module.readable(source)
        assert "$f(x) = x^{2} \\% 3$" in cleaned
        assert "$$A = B$$" in cleaned


class TestWhatGoesOnTheSheet:
    def _arms(self, module: Any) -> dict[str, dict[str, Any]]:
        book = {
            "lc_wrong_1": _payload("lc_wrong_1", sound=False),
            "lc_wrong_2": _payload("lc_wrong_2", sound=False),
            "rag_wrong_1": _payload("rag_wrong_1", sound=True),
            "both_1": _payload("both_1", sound=True),
        }
        rag = {
            "lc_wrong_1": _payload("lc_wrong_1", sound=True),
            "lc_wrong_2": _payload("lc_wrong_2", sound=True),
            "rag_wrong_1": _payload("rag_wrong_1", sound=False),
            "both_1": _payload("both_1", sound=True),
        }
        return {module.rq4_report.BOOK_ORDER: book, module.rq4_report.RAG: rag}

    def test_each_kind_is_taken_from_the_arm_whose_solution_is_in_question(self) -> None:
        """A solution the judge called wrong is shown from the arm that wrote it:
        that verdict is what a person is being asked to check."""
        module = _sheet()
        chosen = module.pick(
            self._arms(module), sorted(self._arms(module)[module.rq4_report.BOOK_ORDER]), 0
        )
        by_kind = {kind: (item, arm) for item, arm, kind in chosen}
        assert by_kind["lc_judged_wrong"][1] == module.rq4_report.BOOK_ORDER
        assert by_kind["rag_judged_wrong"][1] == module.rq4_report.RAG
        assert {kind for _, _, kind in chosen} <= {
            "lc_judged_wrong",
            "rag_judged_wrong",
            "control_judged_right",
        }

    def test_the_order_is_seeded_and_not_grouped_by_kind(self) -> None:
        module = _sheet()
        arms = self._arms(module)
        items = sorted(arms[module.rq4_report.BOOK_ORDER])
        assert module.pick(arms, items, 0) == module.pick(arms, items, 0)

    def test_it_asks_for_no_more_than_it_has(self) -> None:
        module = _sheet()
        arms = self._arms(module)
        chosen = module.pick(arms, sorted(arms[module.rq4_report.BOOK_ORDER]), 1)
        assert len(chosen) == 4  # two discordant one way, one the other, one control
