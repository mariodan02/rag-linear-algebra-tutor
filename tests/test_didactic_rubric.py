"""The didactic grid: its gates, and its agreement with the frozen chapter.

The instrument is not this file's to choose --- Chapter 2 is submitted and names
it: eleven indicators, three families, coded 1 present / 0 absent. So the tests
that matter here hold the shipped grid against that chapter, and hold the
refusals that keep a draft from being scored as if it were the baseline's.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from linalg_rag.evaluation.didactic import (
    INDICATOR_COUNT,
    DidacticProvenance,
    DidacticRubricError,
    DraftDidacticRubricError,
    IndicatorFamily,
    IndicatorScope,
    SolutionRule,
    load_didactic_rubric,
)

REPO = Path(__file__).resolve().parent.parent
SHIPPED = REPO / "eval_sets" / "didactic" / "rubric.yaml"
CHAPTER = REPO / "docs" / "chapters" / "02_sota.tex"


def _payload() -> dict[str, Any]:
    loaded: dict[str, Any] = yaml.safe_load(SHIPPED.read_text(encoding="utf-8"))
    return loaded


def _write(tmp_path: Path, payload: dict[str, Any]) -> Path:
    path = tmp_path / "rubric.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


class TestTheShippedGrid:
    def test_it_loads_only_as_a_draft(self) -> None:
        """The baseline study is not in this repository, so the definitions were
        reconstructed: nothing may score against them silently (D123)."""
        with pytest.raises(DraftDidacticRubricError):
            load_didactic_rubric(SHIPPED)
        rubric = load_didactic_rubric(SHIPPED, allow_draft=True)
        assert rubric.provenance is DidacticProvenance.DRAFT
        assert rubric.is_draft

    def test_it_is_the_instrument_chapter_two_declares(self) -> None:
        """Eleven indicators in three families, with the chapter's own names.

        Chapter 2 names them, so a rubric that renamed or dropped
        one would be a different instrument reported under the declared one's
        name --- and compared against a published baseline it no longer matches.
        """
        rubric = load_didactic_rubric(SHIPPED, allow_draft=True)
        assert len(rubric.indicators) == INDICATOR_COUNT
        if not CHAPTER.is_file():
            pytest.skip("the thesis text is not in this checkout")
        text = CHAPTER.read_text(encoding="utf-8")
        for indicator in rubric.indicators:
            spoken = indicator.id.replace("_", " ")
            assert re.search(spoken, text), f"{indicator.id} is not named in Chapter 2"
        families = {i.family for i in rubric.indicators}
        assert families == set(IndicatorFamily)
        counts = {f: sum(1 for i in rubric.indicators if i.family is f) for f in IndicatorFamily}
        assert counts == {
            IndicatorFamily.CONTENT: 3,
            IndicatorFamily.PROCESS: 3,
            IndicatorFamily.PEDAGOGICAL: 5,
        }

    def test_the_step_level_extension_is_declared_and_bounded(self) -> None:
        """D123's own addition: the indicators a step can answer are coded per
        step, the ones only a whole explanation can answer are not."""
        rubric = load_didactic_rubric(SHIPPED, allow_draft=True)
        per_step = {i.id for i in rubric.scoped(IndicatorScope.STEP)}
        assert per_step == {"specificity", "clarity", "strategy", "representation", "citation"}
        assert "alternate_approaches" not in per_step
        assert rubric.solution_rule is SolutionRule.MAJORITY_OF_STEPS

    def test_every_indicator_tells_a_coder_what_does_not_count(self) -> None:
        for indicator in load_didactic_rubric(SHIPPED, allow_draft=True).indicators:
            assert indicator.coder_guidance.strip()
            assert indicator.definition.strip()

    def test_correctness_is_a_presentation_judgement_not_a_second_verdict(self) -> None:
        """The CAS and the validator decide the mathematics (D1, D3). A coder
        re-adjudicating it would make this a weaker correctness figure."""
        found = next(
            i
            for i in load_didactic_rubric(SHIPPED, allow_draft=True).indicators
            if i.id == "correctness"
        )
        assert "not check the arithmetic" in found.coder_guidance.replace("do ", "")
        assert found.scope is IndicatorScope.SOLUTION


class TestTheRefusals:
    def test_a_grid_of_another_size_is_refused(self, tmp_path: Path) -> None:
        payload = _payload()
        payload["indicators"] = payload["indicators"][:-1]
        with pytest.raises(DidacticRubricError, match="10 indicators"):
            load_didactic_rubric(_write(tmp_path, payload), allow_draft=True)

    def test_a_duplicate_indicator_id_is_refused(self, tmp_path: Path) -> None:
        payload = _payload()
        payload["indicators"][1]["id"] = payload["indicators"][0]["id"]
        with pytest.raises(DidacticRubricError, match="appears twice"):
            load_didactic_rubric(_write(tmp_path, payload), allow_draft=True)

    def test_claiming_the_baseline_without_a_signature_is_refused(self, tmp_path: Path) -> None:
        payload = _payload()
        payload["provenance"] = "baseline_transcribed"
        with pytest.raises(DidacticRubricError, match="validated_by"):
            load_didactic_rubric(_write(tmp_path, payload), allow_draft=True)

    def test_a_signed_transcription_loads_without_the_draft_flag(self, tmp_path: Path) -> None:
        payload = _payload()
        payload |= {
            "provenance": "baseline_transcribed",
            "validated_by": "mario",
            "validated_on": "2026-09-19",
        }
        rubric = load_didactic_rubric(_write(tmp_path, payload))
        assert not rubric.is_draft

    def test_a_missing_file_says_so(self, tmp_path: Path) -> None:
        with pytest.raises(DidacticRubricError, match="no didactic rubric"):
            load_didactic_rubric(tmp_path / "absent.yaml")

    def test_something_that_is_not_a_rubric_is_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "rubric.yaml"
        path.write_text("- just\n- a list\n", encoding="utf-8")
        with pytest.raises(DidacticRubricError, match="mapping"):
            load_didactic_rubric(path)
