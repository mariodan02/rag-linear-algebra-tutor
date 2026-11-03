"""The notational rubric's gates (D50).

What is worth testing here is not that YAML parses. It is that the three ways a
rubric can quietly stop meaning what it claims are refused: a draft scored as
though it were the course's, an `instructor` provenance nobody signed, and two
conventions answering to one id.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from linalg_rag.evaluation.notation import (
    ConventionFamily,
    DraftRubricError,
    NotationProvenance,
    NotationRubricError,
    load_notation_rubric,
)

SHIPPED = Path(__file__).resolve().parent.parent / "eval_sets" / "notation" / "rubric.yaml"


def write(path: Path, payload: dict[str, object]) -> Path:
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def rubric(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "version": "t1",
        "provenance": "draft",
        "conventions": [
            {
                "id": "kernel_symbol",
                "family": "object_symbols",
                "convention": "ker f, lowercase",
                "coder_guidance": "non-conforming for Ker",
            }
        ],
    }
    payload.update(overrides)
    return payload


class TestTheDraftGate:
    def test_a_draft_is_refused_unless_the_caller_accepts_one(self, tmp_path: Path) -> None:
        path = write(tmp_path / "r.yaml", rubric())
        with pytest.raises(DraftRubricError, match="figure about the textbooks"):
            load_notation_rubric(path)

    def test_a_draft_loads_when_the_caller_declares_it(self, tmp_path: Path) -> None:
        path = write(tmp_path / "r.yaml", rubric())
        assert load_notation_rubric(path, allow_draft=True).is_draft

    def test_an_instructor_rubric_needs_a_signature(self, tmp_path: Path) -> None:
        """The failure this catches is flipping provenance and nothing else.

        Changing one word would otherwise turn a draft into the course's own
        conventions, and every score taken afterwards would drop the caveat.
        """
        path = write(tmp_path / "r.yaml", rubric(provenance="instructor"))
        with pytest.raises(NotationRubricError, match="carries no validated_by"):
            load_notation_rubric(path)

    def test_a_signed_instructor_rubric_loads_and_is_not_a_draft(self, tmp_path: Path) -> None:
        path = write(
            tmp_path / "r.yaml",
            rubric(provenance="instructor", validated_by="G. Albano", validated_on="2026-09-01"),
        )
        loaded = load_notation_rubric(path)
        assert loaded.provenance is NotationProvenance.INSTRUCTOR
        assert not loaded.is_draft


class TestWhatMakesACodedSheetReadable:
    def test_two_conventions_may_not_share_an_id(self, tmp_path: Path) -> None:
        entry = {
            "id": "kernel_symbol",
            "family": "object_symbols",
            "convention": "x",
            "coder_guidance": "y",
        }
        path = write(tmp_path / "r.yaml", rubric(conventions=[entry, dict(entry)]))
        with pytest.raises(NotationRubricError, match="appears twice"):
            load_notation_rubric(path)

    def test_coder_guidance_is_required(self, tmp_path: Path) -> None:
        """Without it the double-coded subset measures the rubric, not the system."""
        path = write(
            tmp_path / "r.yaml",
            rubric(
                conventions=[
                    {"id": "k", "family": "object_symbols", "convention": "ker f"},
                ]
            ),
        )
        with pytest.raises(NotationRubricError, match="not a notation rubric"):
            load_notation_rubric(path)

    def test_a_missing_file_says_so(self, tmp_path: Path) -> None:
        with pytest.raises(NotationRubricError, match="no notation rubric"):
            load_notation_rubric(tmp_path / "absent.yaml")


class TestTheShippedRubric:
    def test_it_ships_adopted_and_loads_without_the_opt_in(self) -> None:
        """It shipped as a draft until 2026-09-07 and no longer does.

        The route was not the one the file described --- there are still no
        course notes here. It is an identity instead: the course's instructor
        authored both corpus books, so conventions measured from them are hers.
        The rubric records the argument and what it does not close.
        """
        loaded = load_notation_rubric(SHIPPED)
        assert not loaded.is_draft
        assert loaded.validated_by

    def test_a_draft_is_still_refused(self, tmp_path: Path) -> None:
        """The guard now has no live case in the repository, so it is held up
        against a planted one --- otherwise adopting the shipped file would have
        quietly removed the only test of the gate."""
        planted = tmp_path / "draft.yaml"
        planted.write_text(
            SHIPPED.read_text(encoding="utf-8").replace(
                "provenance: instructor", "provenance: draft", 1
            ),
            encoding="utf-8",
        )
        with pytest.raises(DraftRubricError):
            load_notation_rubric(planted)
        assert load_notation_rubric(planted, allow_draft=True).is_draft

    def test_every_convention_carries_guidance_and_a_family(self) -> None:
        loaded = load_notation_rubric(SHIPPED)
        for convention in loaded.conventions:
            assert convention.coder_guidance.strip()
            assert isinstance(convention.family, ConventionFamily)

    def test_the_exclusions_are_carried_rather_than_dropped(self) -> None:
        """D25's restriction is only auditable if what it removed is visible.

        The determinant is the case that matters: two forms in heavy use in one
        book. If `excluded` were ever emptied, a later reader would have no way
        to tell a measured exclusion from an entry nobody thought of.
        """
        loaded = load_notation_rubric(SHIPPED)
        excluded = {entry.id for entry in loaded.excluded}
        assert "determinant_notation" in excluded
        assert excluded.isdisjoint({c.id for c in loaded.conventions})
