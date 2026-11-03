"""The verifier as a component and as an agent tool. All fixtures synthetic."""

from __future__ import annotations

import json

import pytest

from linalg_rag.config import ComponentConfig
from linalg_rag.models.registry import registry_for
from linalg_rag.protocols import AgentInvocable, VerificationTool
from linalg_rag.types import (
    AbstentionReason,
    ClaimKind,
    ClaimSyntax,
    FormalClaim,
    SolutionStep,
    VerificationOutcome,
    worst_outcome,
)
from linalg_rag.verification.sympy_tool import SympyVerifier

PARAMS = {"tolerance": None, "seconds": 20.0, "max_entries": 1000}

RANK_ONE = {
    "kind": "rank",
    "field": "QQ",
    "matrix": [["1", "1"], ["1", "1"]],
    "integer": 1,
}
RANK_TWO = {**RANK_ONE, "integer": 2}


def verifier() -> SympyVerifier:
    return SympyVerifier(**PARAMS)  # type: ignore[arg-type]


def claim_of(payload: dict[str, object], *, claim_id: str = "c1") -> FormalClaim:
    return FormalClaim(
        claim_id=claim_id,
        kind=ClaimKind(payload["kind"]),  # type: ignore[arg-type]
        expression=json.dumps(payload),
        syntax=ClaimSyntax.CLAIM_JSON,
    )


class TestRegistration:
    def test_it_builds_from_a_config(self) -> None:
        built = registry_for("verifier").build(ComponentConfig(kind="sympy", params=PARAMS))
        assert isinstance(built, SympyVerifier)

    def test_it_satisfies_both_protocols(self) -> None:
        instance = verifier()
        assert isinstance(instance, VerificationTool)
        assert isinstance(instance, AgentInvocable)

    def test_the_budgets_have_no_defaults(self) -> None:
        """A config that omits one must fail to build, not adopt a number."""
        with pytest.raises(TypeError):
            SympyVerifier(tolerance=None, seconds=1.0)  # type: ignore[call-arg]

    def test_supported_kinds_are_advertised(self) -> None:
        assert ClaimKind.RANK in verifier().supported_claim_kinds
        assert ClaimKind.OTHER not in verifier().supported_claim_kinds


class TestTypedFace:
    def test_a_true_claim_verifies(self) -> None:
        result = verifier().verify(claim_of(RANK_ONE))
        assert result.outcome is VerificationOutcome.VERIFIED
        assert result.claim_id == "c1"

    def test_a_false_claim_is_refuted(self) -> None:
        assert verifier().verify(claim_of(RANK_TWO)).outcome is VerificationOutcome.REFUTED

    def test_every_result_carries_provenance(self) -> None:
        """A verdict that cannot be attributed to a configuration cannot be cited."""
        result = verifier().verify(claim_of(RANK_ONE))
        assert result.provenance.component == "verifier"
        assert result.provenance.config_hash
        assert result.provenance.parameters["seconds"] == 20.0
        assert result.elapsed_ms is not None

    def test_the_config_hash_changes_with_the_tolerance(self) -> None:
        """The tolerance that produced a result is recorded next to it (D16)."""
        strict = SympyVerifier(tolerance=None, seconds=20.0, max_entries=1000)
        loose = SympyVerifier(tolerance=1e-3, seconds=20.0, max_entries=1000)
        assert (
            strict.verify(claim_of(RANK_ONE)).provenance.config_hash
            != loose.verify(claim_of(RANK_ONE)).provenance.config_hash
        )

    def test_a_non_json_syntax_abstains(self) -> None:
        claim = FormalClaim(
            claim_id="c1",
            kind=ClaimKind.RANK,
            expression="rank(A) = 1",
            syntax=ClaimSyntax.PYTHON_EXPR,
        )
        result = verifier().verify(claim)
        assert result.outcome is VerificationOutcome.ABSTAINED
        assert result.abstention_reason is AbstentionReason.UNPARSEABLE

    def test_malformed_json_abstains(self) -> None:
        claim = FormalClaim(
            claim_id="c1",
            kind=ClaimKind.RANK,
            expression="{not json",
            syntax=ClaimSyntax.CLAIM_JSON,
        )
        assert verifier().verify(claim).outcome is VerificationOutcome.ABSTAINED

    def test_a_label_that_disagrees_with_the_payload_abstains(self) -> None:
        """Two statements of the kind that disagree: neither is what was asserted."""
        claim = FormalClaim(
            claim_id="c1",
            kind=ClaimKind.NULLITY,
            expression=json.dumps(RANK_ONE),
            syntax=ClaimSyntax.CLAIM_JSON,
        )
        result = verifier().verify(claim)
        assert result.outcome is VerificationOutcome.ABSTAINED
        assert "declares" in (result.detail or "")


class TestSteps:
    def test_a_step_yields_one_result_per_claim(self) -> None:
        step = SolutionStep(
            step_index=0,
            statement="the rank is one, and it is not two",
            claims=(claim_of(RANK_ONE, claim_id="a"), claim_of(RANK_TWO, claim_id="b")),
        )
        results = verifier().verify_step(step)
        assert [r.claim_id for r in results] == ["a", "b"]
        assert [r.step_index for r in results] == [0, 0]

    def test_nothing_is_combined_at_this_level(self) -> None:
        """Combining is the reporting layer's job (D3), and doing it here would
        hide which claim was responsible."""
        step = SolutionStep(
            step_index=0,
            statement="one right, one wrong",
            claims=(claim_of(RANK_ONE, claim_id="a"), claim_of(RANK_TWO, claim_id="b")),
        )
        results = verifier().verify_step(step)
        assert len(results) == 2
        assert worst_outcome([r.outcome for r in results]) is VerificationOutcome.REFUTED

    def test_a_prose_step_yields_nothing_rather_than_a_vacuous_pass(self) -> None:
        step = SolutionStep(step_index=0, statement="we now recall the definition")
        assert verifier().verify_step(step) == ()


class TestAgentFace:
    def test_the_tool_spec_names_the_supported_kinds(self) -> None:
        spec = verifier().tool_spec()
        assert spec.name == "verify_claim"
        assert "rank" in spec.description
        assert "abstained" in spec.description.lower()
        assert spec.input_schema["required"] == ["claim_id", "claim"]

    def test_a_well_formed_invocation_succeeds(self) -> None:
        result = verifier().invoke({"claim_id": "x", "claim": RANK_ONE})
        assert result.succeeded
        assert result.payload["outcome"] == "verified"
        assert result.latency_ms is not None

    def test_a_refutation_is_a_successful_invocation(self) -> None:
        """The tool worked; the claim was wrong. Those are different things."""
        result = verifier().invoke({"claim_id": "x", "claim": RANK_TWO})
        assert result.succeeded
        assert result.payload["outcome"] == "refuted"

    @pytest.mark.parametrize(
        "arguments",
        [
            {},
            {"claim_id": "x"},
            {"claim": RANK_ONE},
            {"claim_id": "", "claim": RANK_ONE},
            {"claim_id": 7, "claim": RANK_ONE},
            {"claim_id": "x", "claim": "not an object"},
            {"claim_id": "x", "claim": {"kind": "rank"}},
            {"claim_id": "x", "claim": {"kind": "nonsense", "field": "QQ"}},
        ],
    )
    def test_bad_arguments_come_back_as_failures_never_exceptions(
        self, arguments: dict[str, object]
    ) -> None:
        """Raising would abort a trajectory the agent could have repaired."""
        result = verifier().invoke(arguments)
        assert not result.succeeded
        assert result.error

    def test_an_unsupported_kind_is_a_successful_abstention(self) -> None:
        result = verifier().invoke({"claim_id": "x", "claim": {"kind": "other", "field": "QQ"}})
        assert result.succeeded
        assert result.payload["outcome"] == "abstained"
        assert result.payload["abstention_reason"] == "unsupported_claim_kind"

    def test_the_tool_can_be_called_repeatedly_with_no_shared_state(self) -> None:
        """The agent may call it any number of times, in any order."""
        instance = verifier()
        outcomes = [
            instance.invoke({"claim_id": str(i), "claim": payload}).payload["outcome"]
            for i, payload in enumerate([RANK_ONE, RANK_TWO, RANK_ONE, RANK_TWO])
        ]
        assert outcomes == ["verified", "refuted", "verified", "refuted"]
