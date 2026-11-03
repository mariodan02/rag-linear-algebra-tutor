"""Attribution over the D123 sample (D37): the versioned rule, on the steps' prose only."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

REPO = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    path = REPO / "scripts" / "attribution_sample.py"
    spec = importlib.util.spec_from_file_location("attribution_sample", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


a = _load()


def test_only_the_steps_are_read_not_the_problem() -> None:
    sheet = (
        "# h\n\n## S001\n\n**Problema**\n\nsecondo il libro di testo\n\n**Soluzione**\n\n"
        "1. Uno.\n2. Due.\n\n*Per ogni passo:* x\n"
    )
    assert a.prose(sheet) == {"S001": "Uno.\nDue."}


def test_the_sample_is_scored_with_the_shipped_rule(tmp_path: Path) -> None:
    sheet = tmp_path / "scheda_didattica.md"
    sheet.write_text(
        "# h\n\n## S001\n\n**Problema**\n\nP\n\n**Soluzione**\n\n1. Calcolo.\n\n*Per ogni passo:* x\n",
        encoding="utf-8",
    )
    assert a.main([str(tmp_path), "--out", str(tmp_path / "out")]) == 0
    assert "S001,0" in (tmp_path / "out" / "attribuzione.csv").read_text(encoding="utf-8")
