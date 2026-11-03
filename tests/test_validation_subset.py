"""The ten solutions the author codes blind to validate the automatic tools (D129)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

REPO = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    path = REPO / "scripts" / "validation_subset.py"
    spec = importlib.util.spec_from_file_location("validation_subset", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


subset = _load()

KEY = [{"blind_code": f"S{n:03d}", "item_id": f"gal-p{(n + 1) // 2:03d}-a"} for n in range(1, 61)]


class TestTheDraw:
    def test_it_draws_items_and_takes_both_solutions_of_each(self) -> None:
        codes = subset.draw(KEY)
        items = {row["item_id"] for row in KEY if row["blind_code"] in codes}
        assert len(items) == subset.ITEMS and len(codes) == 2 * subset.ITEMS

    def test_the_declared_seed_draws_the_same_solutions_every_time(self) -> None:
        assert subset.draw(KEY) == subset.draw(KEY)
        assert subset.draw(KEY, seed=1) != subset.draw(KEY)


class TestItStaysBlind:
    def test_the_new_codes_hide_the_old_ones_and_their_order(self) -> None:
        codes = subset.draw(KEY)
        new = subset.relabel(codes)
        assert sorted(new.values()) == [f"V{i:02d}" for i in range(1, len(codes) + 1)]
        # the V order is not the S order, or V01 would be the first S drawn
        assert [new[c] for c in codes] != sorted(new.values())

    def test_the_sheet_keeps_its_header_and_only_the_chosen_blocks_renamed(self) -> None:
        text = "# head\n\n## S001\nuno\n\n## S002\ndue\n\n## S003\ntre\n"
        kept = subset.renamed_sheet(
            subset.filter_sheet(text, {"S001", "S003"}), {"S001": "V02", "S003": "V01"}
        )
        assert kept.startswith("# head")
        assert "S00" not in kept and "due" not in kept
        assert kept.index("## V01") < kept.index("tre") < kept.index("## V02") < kept.index("uno")

    def test_the_keys_never_reach_the_folders_the_page_reads(self, tmp_path: Path) -> None:
        source = tmp_path / "src"
        source.mkdir()
        (source / "chiave_didattica.csv").write_text("blind_code,run_dir\nS001,arm\n")
        (source / "codifica_didattica.csv").write_text("blind_code,unit\nS001,passo 1\n")
        (source / "scheda.md").write_text("# h\n\n## S001\nx\n")
        subset.copy_filtered(source, tmp_path / "out", {"S001": "V01"})
        assert not (tmp_path / "out" / "chiave_didattica.csv").exists()
        assert "V01" in (tmp_path / "out" / "codifica_didattica.csv").read_text()


def test_the_page_reads_validation_blocks_too() -> None:
    page = _page()
    assert page._BLOCK.match("## V07")


def _page() -> ModuleType:
    path = REPO / "scripts" / "coding_page.py"
    spec = importlib.util.spec_from_file_location("coding_page", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module
