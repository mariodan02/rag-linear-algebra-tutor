"""Invariants the core data models enforce at construction.

Each of these is a modelling decision the thesis depends on, so each is asserted
rather than trusted: undecidability is not falsity, a stratum is fixed per item,
and a chunk cannot claim to both contain and sever the same unit.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from linalg_rag.types import (
    AbstentionReason,
    Chunk,
    ClaimKind,
    ComponentProvenance,
    ContainedUnit,
    ContentRef,
    EvaluationItem,
    ExtractedUnit,
    SeveranceSide,
    SeveredUnit,
    Solution,
    SolutionStep,
    SourceDocument,
    StructuralRole,
    VerifiabilityStratum,
    VerificationOutcome,
    VerificationResult,
)

PROVENANCE = ComponentProvenance(
    component="test", implementation="tests.test_types", config_hash="0" * 64
)


class TestVerificationResult:
    def test_abstention_must_state_a_reason(self) -> None:
        with pytest.raises(ValidationError, match="could not decide"):
            VerificationResult(
                claim_id="c1",
                outcome=VerificationOutcome.ABSTAINED,
                provenance=PROVENANCE,
            )

    def test_a_reason_is_meaningless_without_abstention(self) -> None:
        with pytest.raises(ValidationError, match="only meaningful"):
            VerificationResult(
                claim_id="c1",
                outcome=VerificationOutcome.VERIFIED,
                abstention_reason=AbstentionReason.TIMEOUT,
                provenance=PROVENANCE,
            )

    def test_result_has_no_truth_value(self) -> None:
        # `if result:` would collapse ABSTAINED into False, which is the exact
        # conflation the three-outcome model exists to prevent.
        result = VerificationResult(
            claim_id="c1",
            outcome=VerificationOutcome.ABSTAINED,
            abstention_reason=AbstentionReason.UNDECIDABLE,
            provenance=PROVENANCE,
        )

        with pytest.raises(TypeError, match="no truth value"):
            bool(result)

    def test_counterexamples_belong_to_refutations(self) -> None:
        with pytest.raises(ValidationError, match="counterexample"):
            VerificationResult(
                claim_id="c1",
                outcome=VerificationOutcome.VERIFIED,
                counterexample="synthetic witness",
                provenance=PROVENANCE,
            )


class TestChunk:
    def _chunk(self, **overrides: object) -> Chunk:
        payload: dict[str, object] = {
            "chunk_id": "c0",
            "document_id": "synthetic-doc",
            "text": "synthetic",
            "ordinal": 0,
            "char_start": 0,
            "char_end": 9,
            "strategy": "fixture",
            "provenance": PROVENANCE,
        }
        payload.update(overrides)
        return Chunk(**payload)  # type: ignore[arg-type]

    def test_a_unit_cannot_be_both_contained_and_severed(self) -> None:
        severed = SeveredUnit(
            unit_id="u1",
            role=StructuralRole.THEOREM,
            side=SeveranceSide.TAIL,
            retained_characters=3,
            unit_characters=10,
        )

        with pytest.raises(ValidationError, match="both contained and severed"):
            self._chunk(
                contained_units=(ContainedUnit(unit_id="u1", role=StructuralRole.DEFINITION),),
                severed_units=(severed,),
            )

    def test_duplicate_contained_units_are_rejected(self) -> None:
        """Same unit id twice, and deliberately with *different* roles.

        Once containment carries a role (D45), the tempting bug is to treat two
        entries as distinct because their roles differ. They are not: a unit has
        one role, and two rows claiming otherwise mean the accounting is wrong
        upstream. Rejected on the id alone.
        """
        with pytest.raises(ValidationError, match="duplicate unit ids"):
            self._chunk(
                contained_units=(
                    ContainedUnit(unit_id="u1", role=StructuralRole.DEFINITION),
                    ContainedUnit(unit_id="u1", role=StructuralRole.THEOREM),
                )
            )

    def test_retained_cannot_exceed_the_unit(self) -> None:
        with pytest.raises(ValidationError, match="cannot exceed"):
            SeveredUnit(
                unit_id="u1",
                role=StructuralRole.PROOF,
                side=SeveranceSide.HEAD,
                retained_characters=11,
                unit_characters=10,
            )


class TestExtractedUnit:
    def test_role_posterior_must_be_a_distribution(self) -> None:
        with pytest.raises(ValidationError, match="sum to 1"):
            ExtractedUnit(
                unit_id="u1",
                document_id="d",
                text="synthetic",
                char_start=0,
                char_end=9,
                page_start=1,
                page_end=1,
                role=StructuralRole.THEOREM,
                role_confidence=0.6,
                role_posterior={StructuralRole.THEOREM: 0.6},
                inference_method="fixture",
            )

    def test_confidence_threshold_must_be_explicit(self) -> None:
        unit = ExtractedUnit(
            unit_id="u1",
            document_id="d",
            text="synthetic",
            char_start=0,
            char_end=9,
            page_start=1,
            page_end=1,
            role=StructuralRole.THEOREM,
            role_confidence=0.6,
            inference_method="fixture",
        )

        assert unit.is_confidently(StructuralRole.THEOREM, threshold=0.5)
        assert not unit.is_confidently(StructuralRole.THEOREM, threshold=0.9)
        assert not unit.is_confidently(StructuralRole.PROOF, threshold=0.1)


class TestEvaluationItem:
    def _item(self, **overrides: object) -> EvaluationItem:
        payload: dict[str, object] = {
            "item_id": "synthetic-1",
            "topic": "synthetic topic",
            "stratum": VerifiabilityStratum.FULLY,
            "problem_ref": ContentRef(relative_path="problems/synthetic-1.txt"),
        }
        payload.update(overrides)
        return EvaluationItem(**payload)  # type: ignore[arg-type]

    def test_inline_problem_text_is_impossible(self) -> None:
        # extra="forbid" is what keeps derived text out of a versioned file (D47).
        with pytest.raises(ValidationError):
            self._item(problem_text="a problem statement that must never be stored here")

    def test_unverifiable_items_cannot_declare_claim_kinds(self) -> None:
        with pytest.raises(ValidationError, match="decidable check"):
            self._item(
                stratum=VerifiabilityStratum.NOT,
                expected_claim_kinds=(ClaimKind.RANK,),
            )

    def test_content_refs_must_stay_inside_the_content_root(self) -> None:
        with pytest.raises(ValidationError, match="escape"):
            ContentRef(relative_path="../../elsewhere.txt")

    def test_resolving_into_a_versioned_root_is_refused(self, tmp_path: Path) -> None:
        from linalg_rag.safety import CorpusLeakError, repository_root

        root = repository_root()
        if root is None:
            pytest.skip("not in a repository checkout")

        ref = ContentRef(relative_path="problems/synthetic-1.txt")

        assert ref.resolve(tmp_path).name == "synthetic-1.txt"
        with pytest.raises(CorpusLeakError):
            ref.resolve(root / "src")


class TestSolution:
    def test_step_indices_must_be_contiguous(self) -> None:
        with pytest.raises(ValidationError, match="contiguous"):
            Solution(
                solution_id="s1",
                item_id="synthetic-1",
                steps=(
                    SolutionStep(step_index=0, statement="synthetic step"),
                    SolutionStep(step_index=2, statement="synthetic step"),
                ),
                provenance=PROVENANCE,
            )

    def test_a_step_cannot_depend_on_a_later_step(self) -> None:
        with pytest.raises(ValidationError, match="earlier steps"):
            SolutionStep(step_index=1, statement="synthetic step", depends_on=(2,))

    def test_final_step_is_addressable(self) -> None:
        solution = Solution(
            solution_id="s1",
            item_id="synthetic-1",
            steps=(
                SolutionStep(step_index=0, statement="synthetic step"),
                SolutionStep(step_index=1, statement="synthetic step", is_final=True),
            ),
            provenance=PROVENANCE,
        )

        assert solution.final_step is not None
        assert solution.final_step.step_index == 1


class TestSourceDocument:
    def test_absolute_paths_are_rejected(self) -> None:
        with pytest.raises(ValidationError, match="relative"):
            SourceDocument(
                document_id="d",
                relative_path="/absolute/synthetic.pdf",
                sha256="0" * 64,
                page_count=1,
            )

    def test_malformed_checksum_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="SHA-256"):
            SourceDocument(
                document_id="d",
                relative_path="raw/synthetic.pdf",
                sha256="not-a-digest",
                page_count=1,
            )


class TestClaimIdsAreUniqueWithinASolution:
    """A claim id identifies one claim, or it identifies nothing.

    The invariant was load-bearing long before it was checked:
    `VerificationResult.claim_id` is how an outcome finds its claim again, and
    `solution_correctness` takes a `Mapping[claim_id, outcome]`. Unchecked, a
    duplicate did not raise --- it **erased an outcome**, and a REFUTED claim
    followed by a VERIFIED one left the derivation reported as VERIFIED.
    """

    def solution(self, first_id: str, second_id: str):  # type: ignore[no-untyped-def]
        from linalg_rag.types import (
            ClaimKind,
            ComponentProvenance,
            FormalClaim,
            Solution,
            SolutionStep,
        )

        provenance = ComponentProvenance(
            component="test", implementation="tests.test_types", config_hash="0" * 64
        )
        return Solution(
            solution_id="sol-1",
            item_id="item-1",
            provenance=provenance,
            steps=(
                SolutionStep(
                    step_index=0,
                    statement="first",
                    claims=(
                        FormalClaim(claim_id=first_id, kind=ClaimKind.EQUALITY, expression="1 = 2"),
                    ),
                ),
                SolutionStep(
                    step_index=1,
                    statement="second",
                    is_final=True,
                    claims=(
                        FormalClaim(
                            claim_id=second_id, kind=ClaimKind.EQUALITY, expression="1 = 1"
                        ),
                    ),
                ),
            ),
        )

    def test_a_duplicate_across_steps_is_refused(self) -> None:
        import pytest

        with pytest.raises(ValueError, match="more than once"):
            self.solution("dup", "dup")

    def test_a_duplicate_within_one_step_is_refused(self) -> None:
        import pytest

        from linalg_rag.types import (
            ClaimKind,
            ComponentProvenance,
            FormalClaim,
            Solution,
            SolutionStep,
        )

        provenance = ComponentProvenance(
            component="test", implementation="tests.test_types", config_hash="0" * 64
        )
        claim = FormalClaim(claim_id="dup", kind=ClaimKind.EQUALITY, expression="1 = 1")
        with pytest.raises(ValueError, match="more than once"):
            Solution(
                solution_id="sol-1",
                item_id="item-1",
                provenance=provenance,
                steps=(
                    SolutionStep(step_index=0, statement="s", claims=(claim, claim), is_final=True),
                ),
            )

    def test_distinct_ids_are_fine(self) -> None:
        """The control: the check must not refuse an ordinary solution."""
        assert self.solution("c0", "c1").steps[1].claims[0].claim_id == "c1"
