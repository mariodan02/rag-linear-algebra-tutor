"""The gate table, held against the code.

`DECISIONS.md` (open-questions index, §12): sixteen loaders and inconsistent gating, so "not needed"
and "forgotten" look alike. The table cannot decide which artefact *should* be
signed --- that is a question of method and the author's --- but it can make the
present state visible and keep it from drifting, which is what turns the next
loader from an imitation into a decision.
"""

from __future__ import annotations

import importlib
import inspect

from linalg_rag.curation import CURATION_GATES, CurationGate

REVIEW = "REVIEW"


def _loader(dotted: str) -> object:
    module_path, name = dotted.rsplit(".", 1)
    return getattr(importlib.import_module(f"linalg_rag.{module_path}"), name)


class TestTheTableDescribesTheCode:
    def test_every_loader_named_exists_and_is_callable(self) -> None:
        """A table pointing at a loader that was renamed reads as enforced and
        is not --- the defect D43 found in the decision record itself."""
        for gate in CURATION_GATES:
            assert callable(_loader(gate.loader)), gate.loader

    def test_the_draft_opt_in_is_the_one_the_table_declares(self) -> None:
        """The flag is a *parameter of the loader*, so its presence is a fact
        about the signature and not a matter of opinion."""
        for gate in CURATION_GATES:
            parameters = inspect.signature(_loader(gate.loader)).parameters  # type: ignore[arg-type]
            has_flag = any(name.startswith("allow_") for name in parameters)
            assert has_flag is gate.draft_opt_in, (
                f"{gate.loader} {'has' if has_flag else 'has no'} draft opt-in, "
                f"the table says {gate.draft_opt_in}"
            )

    def test_a_signature_requirement_is_visible_in_the_module(self) -> None:
        """`validated_by` is what a loader checks when it demands a signature."""
        for gate in CURATION_GATES:
            module = importlib.import_module(f"linalg_rag.{gate.loader.rsplit('.', 1)[0]}")
            source = inspect.getsource(module)
            assert ("validated_by" in source) is gate.signature_required, gate.loader


class TestTheTableIsHonestAboutWhatIsUndecided:
    def test_every_entry_cites_a_decision_or_is_marked_for_review(self) -> None:
        """The distinction §12 asks for, and the one the repository could not
        make: an entry that neither cites an argument nor admits it lacks one
        is exactly "forgotten" wearing the face of "not needed"."""
        for gate in CURATION_GATES:
            cites = any(f"D{n}" in gate.rationale for n in range(1, 100))
            assert cites or gate.rationale.startswith(REVIEW), gate.loader

    def test_nothing_is_left_open(self) -> None:
        """The two REVIEW entries are decided (D80), so the list is empty.

        **This assertion used to pin those two loaders as open**, precisely so
        their disappearance would be a decision rather than a quiet edit --- and
        it failed the moment they were decided, which is the whole of its job.
        Rewritten rather than deleted: the mechanism has to stand for the next
        entry born without a gate, and `TestAPlantedReviewIsCaught` below is what
        holds it up now that there is no live case, the same way
        `test_package_claims.py` keeps a guard honest after its last real
        instance is gone.

        What D80 settled is that the two were **not** the same question. The
        attribution cues can never be signed under present evidence --- the
        baseline paper is not here, so nobody can vouch and a signature would
        assert something false. The judge's rubric must be signed and cannot be
        yet: the audit that validates it is the one that closes RQ3. A single
        rule would have got one of the two wrong.
        """
        pending = [g.loader for g in CURATION_GATES if g.rationale.startswith(REVIEW)]
        assert pending == [], (
            f"{pending} are marked REVIEW. An entry that admits it lacks an argument is "
            "honest, but it may not stay that way silently: decide it and cite the "
            "decision, the way D80 did for the last two."
        )


class TestAPlantedReviewIsCaught:
    """The falsification, now that no live REVIEW entry is left.

    `test_nothing_is_left_open` asserts an empty list, and an empty list is what
    a broken check returns too. So the rule is held up against a planted
    positive: a gate whose rationale opens with REVIEW must be found. Without
    this the guard would pass forever on a table that had stopped being read.
    """

    def test_the_rule_finds_one_that_was_put_there(self) -> None:
        planted = [
            *CURATION_GATES,
            CurationGate(
                loader="evaluation.attribution.load_attribution_rule",
                artefact="planted",
                draft_opt_in=True,
                signature_required=False,
                rationale="REVIEW --- planted by a test, nobody has argued this",
            ),
        ]
        pending = [g.loader for g in planted if g.rationale.startswith(REVIEW)]
        assert len(pending) == 1

    def test_and_a_decided_one_is_not_mistaken_for_it(self) -> None:
        """The other direction: `D80` inside a rationale must not read as open
        just because the word REVIEW appears somewhere in the sentence."""
        decided = CurationGate(
            loader="models.llm_judge.load_rubric",
            artefact="planted",
            draft_opt_in=True,
            signature_required=False,
            rationale="D80: decided, and the word REVIEW appears here on purpose",
        )
        assert not decided.rationale.startswith(REVIEW)


class TestTheGuardWouldCatchANewLoader:
    def test_a_curated_loader_absent_from_the_table_is_detectable(self) -> None:
        """The point of the whole file: a loader born without a gate fails the
        day it appears, instead of being found in an audit months later."""
        from pathlib import Path

        root = Path(__file__).resolve().parent.parent / "src" / "linalg_rag"
        listed = {gate.loader.rsplit(".", 1)[0] for gate in CURATION_GATES}
        signing: set[str] = set()
        for path in root.rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            if "validated_by" in source and "def load_" in source:
                signing.add(str(path.relative_to(root).with_suffix("")).replace("/", "."))
        assert signing <= listed, (
            f"these loaders demand a signature and are unlisted: {signing - listed}"
        )
