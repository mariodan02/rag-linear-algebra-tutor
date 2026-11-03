"""A draft artefact must not load as a validated one, and a typo made it do so.

Four artefacts are gated on a `provenance` field: the notational rubric, the
attribution rule, the judge's rubric and the generator's prompts. The gate is
what keeps a number produced against a draft from reading as a number produced
against something a person vouched for --- D26 for the checklist, D37 for the
cues, D48 for the judge and the prompts.

Two of the four declared `provenance` as a **free string**, and compared it to
the literal `"draft"`. So `provenance: DRAFT` and `provenance: draftt` both read
as *not a draft* and loaded without the opt-in. A draft rubric then produced
scores that looked validated, which is the exact failure the gate exists to
prevent, reachable by a capital letter.

The vocabulary is closed now, and this pins it: a value nobody declared is
refused, and the one declared value still trips the gate. Discovered from the
loaders rather than listed, so a fifth gated artefact is covered when it appears.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from linalg_rag.evaluation.attribution import DraftRuleError, load_attribution_rule
from linalg_rag.evaluation.notation import DraftRubricError as NotationDraftError
from linalg_rag.evaluation.notation import load_notation_rubric
from linalg_rag.generation.prompted import DraftPromptError, load_prompt
from linalg_rag.models.llm_judge import DraftRubricError, load_rubric

ROOT = Path(__file__).resolve().parent.parent

#: Each gated artefact: the shipped file, its loader, the error it raises on a
#: draft, and the keyword that opts in.
GATED: dict[str, tuple[Path, Callable[..., Any], type[Exception], str]] = {
    "judge rubric": (
        ROOT / "eval_sets/judge/rubric.yaml",
        load_rubric,
        DraftRubricError,
        "allow_draft",
    ),
    "generator prompt": (
        ROOT / "prompts/generation/formalise.yaml",
        load_prompt,
        DraftPromptError,
        "allow_draft",
    ),
    "attribution cues": (
        ROOT / "eval_sets/attribution/cues_it.yaml",
        load_attribution_rule,
        DraftRuleError,
        "allow_draft",
    ),
    "notation rubric": (
        ROOT / "eval_sets/notation/rubric.yaml",
        load_notation_rubric,
        NotationDraftError,
        "allow_draft",
    ),
}

#: Values that must be refused as a *vocabulary* error rather than sliding
#: through as "not a draft". The first two are the live defect: a capital letter
#: and a typo.
NOT_A_PROVENANCE = ["DRAFT", "draftt", "bozza", "", "validated_by_nobody"]


PROVENANCE_LINE = re.compile(r"^provenance:.*$", re.MULTILINE)


def rewritten(source: Path, tmp_path: Path, value: str) -> Path:
    """A copy of a shipped artefact with its provenance replaced.

    Matches whatever the line says rather than the literal `provenance: draft`.
    The notation rubric shipped as a draft until 2026-09-07 and no longer does
    (its conventions were measured from books the course's instructor wrote), and
    a helper keyed to the old value would have turned that adoption into a test
    failure about the wrong thing --- or, worse, been "fixed" by dropping the
    file from the table and taking its gate out of the suite.
    """
    text = source.read_text(encoding="utf-8")
    assert PROVENANCE_LINE.search(text), f"{source} declares no provenance"
    target = tmp_path / source.name
    target.write_text(PROVENANCE_LINE.sub(f"provenance: {value}", text, count=1), encoding="utf-8")
    return target


class TestTheGateFires:
    """Tested against a **planted** draft, not against whatever ships today.

    Three of the four artefacts are drafts as this is written and one is not.
    Keyed to the shipped state, this suite would go quiet on each artefact
    exactly when it got adopted --- and the gate matters most for the ones still
    to come.
    """

    @pytest.mark.parametrize("name", sorted(GATED))
    def test_a_draft_is_refused_without_the_opt_in(self, name: str, tmp_path: Path) -> None:
        source, loader, error, _ = GATED[name]
        with pytest.raises(error):
            loader(rewritten(source, tmp_path, "draft"))

    @pytest.mark.parametrize("name", sorted(GATED))
    def test_the_opt_in_is_what_lets_it_through(self, name: str, tmp_path: Path) -> None:
        """The gate does not forbid use; it forbids *undeclared* use. A caveat
        that cannot be opted into would just be removed by the next person."""
        source, loader, _, keyword = GATED[name]
        assert loader(rewritten(source, tmp_path, "draft"), **{keyword: True}) is not None

    def test_the_adopted_one_loads_with_no_opt_in_at_all(self) -> None:
        """The other direction: adopting an artefact has to actually free it."""
        source, loader, _, _ = GATED["notation rubric"]
        assert loader(source) is not None


class TestAnUndeclaredProvenanceIsRefusedRatherThanTreatedAsValidated:
    @pytest.mark.parametrize("name", sorted(GATED))
    @pytest.mark.parametrize("value", NOT_A_PROVENANCE)
    def test_it_does_not_slip_through_the_gate(self, name: str, value: str, tmp_path: Path) -> None:
        source, loader, _error, _ = GATED[name]
        path = rewritten(source, tmp_path, value)
        try:
            loader(path)
        except Exception as raised:
            assert not isinstance(raised, type(None))
            return
        pytest.fail(
            f"{name}: provenance {value!r} loaded without the opt-in. A value nobody "
            "declared reads as 'not a draft', so a draft artefact produces scores that "
            "look validated."
        )


class TestTheCheckWouldHaveCaughtIt:
    def test_the_capital_letter_was_the_defect(self, tmp_path: Path) -> None:
        """Named on its own because it is the case that was live: `DRAFT` is not
        `draft`, and a string comparison said so while a reader would not."""
        source, loader, _, _ = GATED["judge rubric"]
        with pytest.raises(Exception):  # noqa: B017 - any refusal; the point is it is not accepted
            loader(rewritten(source, tmp_path, "DRAFT"))

    def test_the_declared_value_still_works(self) -> None:
        """The other half: a vocabulary that refused everything would refuse the
        artefacts this project actually ships."""
        source, loader, _, keyword = GATED["judge rubric"]
        assert loader(source, **{keyword: True}).is_draft
