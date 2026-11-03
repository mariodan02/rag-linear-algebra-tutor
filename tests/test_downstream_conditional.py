"""D101: the within-cell join, and the confound it exists to measure."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType
from typing import Any

from linalg_rag.types import Chunk, ComponentProvenance, ContainedUnit, StructuralRole

REPO = Path(__file__).resolve().parents[1]
PROVENANCE = ComponentProvenance(component="chunker", implementation="t", config_hash="h")


def _load() -> ModuleType:
    path = REPO / "scripts" / "rq1_downstream_conditional.py"
    spec = importlib.util.spec_from_file_location("rq1_downstream_conditional", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


conditional = _load()


class FakeJudgements:
    def __init__(self, units: dict[str, tuple[str, ...]]) -> None:
        self._units = units

    def judged_items(self) -> tuple[str, ...]:
        return tuple(self._units)

    def units_for(self, item_id: str) -> tuple[str, ...]:
        return self._units.get(item_id, ())


def chunk(chunk_id: str, unit_id: str | None) -> Chunk:
    contained = (ContainedUnit(unit_id=unit_id, role=StructuralRole.THEOREM),) if unit_id else ()
    return Chunk(
        chunk_id=chunk_id,
        document_id="gal",
        text="materiale",
        ordinal=0,
        char_start=0,
        char_end=9,
        strategy="fixed_size",
        contained_units=contained,
        provenance=PROVENANCE,
    )


class TestWhatCountsAsAHit:
    def chunks(self) -> dict[str, Chunk]:
        return {"c1": chunk("c1", "u1"), "c2": chunk("c2", None)}

    def retrieval(self, **ids: list[str]) -> list[dict[str, Any]]:
        return [{"item_id": item, "chunk_ids": got} for item, got in ids.items()]

    def test_a_retrieved_chunk_holding_the_unit_is_a_hit(self) -> None:
        hits = conditional.hits_by_item(
            self.retrieval(i1=["c1", "c2"]), self.chunks(), FakeJudgements({"i1": ("u1",)})
        )
        assert hits == {"i1": True}

    def test_retrieving_only_irrelevant_chunks_is_a_miss(self) -> None:
        hits = conditional.hits_by_item(
            self.retrieval(i1=["c2"]), self.chunks(), FakeJudgements({"i1": ("u1",)})
        )
        assert hits == {"i1": False}

    def test_an_unjudged_item_is_absent_not_a_miss(self) -> None:
        """The 25 items the author cited nothing for say nothing about retrieval,
        and counting them as misses would measure his citation habits (D55)."""
        hits = conditional.hits_by_item(
            self.retrieval(i1=["c1"], i2=["c1"]), self.chunks(), FakeJudgements({"i1": ("u1",)})
        )
        assert set(hits) == {"i1"}


class TestReadingTheOutcomes:
    def test_per_item_records_are_keyed_by_instrument(self, tmp_path: Path) -> None:
        path = tmp_path / "checkpoint.jsonl"
        path.write_text(
            json.dumps(
                {
                    "result": {"item_id": "i1", "stratum": "fully_verifiable"},
                    "records": [
                        {"item_id": "i1", "instrument": "cas", "correct": None},
                        {"item_id": "i1", "instrument": "llm_judge", "correct": True},
                    ],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        outcomes = conditional.outcomes_by_item(path)
        assert outcomes[("i1", "llm_judge")] is True
        assert outcomes[("i1", "cas")] is None

    def test_the_control_csv_reads_an_empty_field_as_undecided(self, tmp_path: Path) -> None:
        """The CAS abstains on most items and writes an empty cell; reading it as
        False would turn an abstention into a wrong answer, which is D2."""
        path = tmp_path / "correctness_gal.csv"
        path.write_text(
            "item_id,stratum,instrument,correct,derivation,note\n"
            "i1,fully_verifiable,cas,,abstained,x\n"
            "i1,fully_verifiable,llm_judge,True,verified,x\n",
            encoding="utf-8",
        )
        outcomes = conditional.control_outcomes(path)
        assert outcomes[("i1", "cas")] is None
        assert outcomes[("i1", "llm_judge")] is True


class TestTheCrossTabulation:
    def test_items_are_split_by_hit_and_counted_per_instrument(self) -> None:
        hits = {"i1": True, "i2": False}
        outcomes = {
            ("i1", "llm_judge"): True,
            ("i2", "llm_judge"): False,
            ("i1", "cas"): None,
            ("i2", "cas"): True,
        }
        strata = {"i1": "fully_verifiable", "i2": "fully_verifiable"}
        counts = conditional.tabulate(hits, outcomes, strata)
        assert counts[("fully_verifiable", "llm_judge", True)] == Counter({"correct": 1})
        assert counts[("fully_verifiable", "llm_judge", False)] == Counter({"incorrect": 1})
        assert counts[("fully_verifiable", "cas", True)] == Counter({"undecided": 1})
        assert counts[("fully_verifiable", "cas", False)] == Counter({"correct": 1})

    def test_an_item_with_no_stratum_is_dropped(self) -> None:
        counts = conditional.tabulate({"i1": True}, {("i1", "llm_judge"): True}, {})
        assert sum(sum(counter.values()) for counter in counts.values()) == 0

    def test_the_same_labels_can_split_another_arms_outcomes(self) -> None:
        """The confound check: the control's outcomes, split by a retrieval arm's
        hit labels. If the gap survives there, it is item difficulty (D101)."""
        hits = {"i1": True, "i2": False}
        strata = {"i1": "fully_verifiable", "i2": "fully_verifiable"}
        control = {("i1", "llm_judge"): True, ("i2", "llm_judge"): False}
        counts = conditional.tabulate(hits, control, strata)
        assert counts[("fully_verifiable", "llm_judge", True)]["correct"] == 1
        assert counts[("fully_verifiable", "llm_judge", False)]["incorrect"] == 1


class TestWhatIsWrittenForTheTable:
    def test_the_written_cells_carry_counts_and_no_item(self) -> None:
        """Counts only: an item id in a results file would tie a figure to an
        exercise statement nobody may redistribute, and the table needs none."""
        counts = conditional.tabulate(
            {"i1": True, "i2": False},
            {("i1", "llm_judge"): True, ("i2", "llm_judge"): False},
            {"i1": "fully_verifiable", "i2": "fully_verifiable"},
        )
        cells = conditional._cells(counts)
        judge = [
            c
            for c in cells
            if c["instrument"] == "llm_judge" and c["stratum"] == "fully_verifiable"
        ]
        assert {(c["hit"], c["correct"], c["incorrect"]) for c in judge} == {
            (True, 1, 0),
            (False, 0, 1),
        }
        assert all(
            set(c) == {"stratum", "instrument", "hit", "correct", "incorrect", "undecided"}
            for c in cells
        )


def test_the_rejudged_checkpoint_is_named_as_rejudge_names_it() -> None:
    """D136: `--rejudged` reads the file `scripts/rejudge.py` wrote beside each checkpoint."""
    name = ".checkpoint-8496ee51f271b836.size2048.k20.ctx28000.qreformulated.jsonl"
    assert (
        conditional.rejudged_name(name)
        == ".checkpoint-8496ee51f271b836.rejudged.size2048.k20.ctx28000.qreformulated.jsonl"
    )
