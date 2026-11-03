"""The verifier as the agent sees it: a tool it may call, or not.

This is the piece that makes the architectural claim real. The verifier is not a
fixed stage in a pipeline --- the agent decides whether a step needs checking,
calls this zero, one or many times, and may call it again after regenerating. So
it implements both faces of the contract: the typed one the evaluation harness
uses (``verify``, ``verify_step``) and the tool one the agent uses
(``tool_spec``, ``invoke``).

Two constraints from ``protocols`` shape the code more than they look:

* **``invoke`` must not raise.** An argument error comes back as a failed
  ``ToolResult`` so the agent can repair it and try again; raising would abort a
  trajectory the agent could have recovered, and that recovery is part of what
  RQ2 measures.
* **Every result carries provenance.** A verification outcome that cannot be
  attributed to a component and a configuration cannot enter the thesis, so the
  budgets are hashed into ``config_hash`` and travel with each verdict --- the
  tolerance that produced a result is recorded next to it, which is what D16
  requires.

**Independence from the generating model is structural here.** Nothing in this
module can reach a model: it takes a claim and a CAS and nothing else. A model
that confabulates a determinant would confabulate a check of it, so the verifier
is a separate decision procedure by construction rather than by discipline.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import ValidationError

from linalg_rag.config import canonical_hash, describe_component
from linalg_rag.models.registry import register_component
from linalg_rag.protocols import ToolResult, ToolSpec
from linalg_rag.types import (
    AbstentionReason,
    ClaimKind,
    ClaimSyntax,
    ComponentProvenance,
    FormalClaim,
    SolutionStep,
    VerificationResult,
)
from linalg_rag.verification.dispatch import Budgets, supported_claim_kinds, verify_claim
from linalg_rag.verification.reference import (
    ReferenceAnswer,
    ReferenceKind,
    check_claim_against_reference,
)
from linalg_rag.verification.schema import ClaimEnvelope
from linalg_rag.verification.verdicts import Verdict, abstained, refuted

__all__ = ["SympyVerifier"]

_TOOL_NAME = "verify_claim"


@register_component("verifier", "sympy")
class SympyVerifier:
    """Deterministic checking of formalised claims, callable as an agent tool.

    The three budgets are constructor parameters with **no defaults**, so a
    configuration that omits one fails to build rather than quietly adopting a
    number that would then sit inside every result (D16).
    """

    def __init__(self, *, tolerance: float | None, seconds: float, max_entries: int) -> None:
        self.budgets = Budgets(tolerance=tolerance, seconds=seconds, max_entries=max_entries)
        self.supported_claim_kinds: frozenset[ClaimKind] = supported_claim_kinds()
        self._config_hash = canonical_hash(
            {"tolerance": tolerance, "seconds": seconds, "max_entries": max_entries}
        )

    # -- provenance ---------------------------------------------------------

    def _provenance(self) -> ComponentProvenance:
        import sympy

        # `config_hash` is passed rather than recomputed: the budgets are
        # hashed once at construction, and the stage is named explicitly because
        # this class carries no `component_name`.
        return describe_component(
            self,
            {
                "tolerance": self.budgets.tolerance,
                "seconds": self.budgets.seconds,
                "max_entries": self.budgets.max_entries,
            },
            component="verifier",
            config_hash=self._config_hash,
            version=sympy.__version__,
        )

    def _result(
        self,
        claim_id: str,
        verdict: Verdict,
        *,
        step_index: int | None,
        elapsed_ms: float,
    ) -> VerificationResult:
        return VerificationResult(
            claim_id=claim_id,
            outcome=verdict.outcome,
            step_index=step_index,
            abstention_reason=verdict.abstention_reason,
            detail=verdict.detail,
            elapsed_ms=elapsed_ms,
            provenance=self._provenance(),
        )

    # -- the typed face -----------------------------------------------------

    def _read(self, claim: FormalClaim) -> ClaimEnvelope | Verdict:
        """Turn a ``FormalClaim`` into an envelope, or say why it cannot be."""
        if claim.syntax is not ClaimSyntax.CLAIM_JSON:
            return abstained(
                AbstentionReason.UNPARSEABLE,
                f"this verifier reads {ClaimSyntax.CLAIM_JSON.value} claims; the claim "
                f"declares {claim.syntax.value}",
            )
        try:
            payload = json.loads(claim.expression)
        except json.JSONDecodeError as exc:
            return abstained(AbstentionReason.UNPARSEABLE, f"the claim is not valid JSON: {exc}")
        if not isinstance(payload, dict):
            return abstained(
                AbstentionReason.UNPARSEABLE,
                f"a claim is a JSON object, got {type(payload).__name__}",
            )
        try:
            envelope = ClaimEnvelope.model_validate(payload)
        except ValidationError as exc:
            return abstained(
                AbstentionReason.UNPARSEABLE, f"the claim does not fit any kind's shape: {exc}"
            )
        if envelope.kind is not claim.kind:
            # Two statements of the kind that disagree. Checking either one would
            # be checking something the claim did not unambiguously assert.
            return abstained(
                AbstentionReason.UNPARSEABLE,
                f"the claim is labelled {claim.kind.value} but its payload declares "
                f"{envelope.kind.value}",
            )
        return envelope

    def verify(
        self, claim: FormalClaim, *, context: Mapping[str, Any] | None = None
    ) -> VerificationResult:
        """Decide one claim, or abstain with a stated reason."""
        started = time.perf_counter()
        read = self._read(claim)
        verdict = read if isinstance(read, Verdict) else verify_claim(read, self.budgets)
        return self._result(
            claim.claim_id,
            verdict,
            step_index=None,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    def verify_step(self, step: SolutionStep) -> tuple[VerificationResult, ...]:
        """Decide every claim in one step.

        Returns one result per claim and combines nothing: the worst-outcome rule
        governs at reporting time (D3), and applying it here would hide which
        claim was responsible.

        A step with no claims yields no results rather than a vacuous
        verification --- it is prose, and prose is the validator's business.
        """
        results = []
        for claim in step.claims:
            started = time.perf_counter()
            read = self._read(claim)
            verdict = read if isinstance(read, Verdict) else verify_claim(read, self.budgets)
            results.append(
                self._result(
                    claim.claim_id,
                    verdict,
                    step_index=step.step_index,
                    elapsed_ms=(time.perf_counter() - started) * 1000.0,
                )
            )
        return tuple(results)

    def verify_answer(
        self, step: SolutionStep, references: Sequence[ReferenceAnswer]
    ) -> tuple[VerificationResult, ...]:
        """Check a final step's claims against a benchmark's reference answers.

        Different question from :meth:`verify_step`, and the difference is the
        point. `verify_step` asks whether each claim is internally true, which a
        claim can be while answering something the item never asked. This asks
        whether what the claims *assert* is what the benchmark says --- the
        "reference counterpart" §2.7.3 names as the precondition for CAS
        checking to mean anything (D28).

        **Which claim answers which sub-answer is declared, not positional**
        (D34). A claim carries `sub_answer`, and it is required exactly where
        the pairing would otherwise be ambiguous: with one claim and one
        sub-answer there is nothing to say, and anywhere else a missing
        declaration abstains rather than falling back to position. The fallback
        is what would restore the assumption --- that the generator emits in the
        benchmark's order --- which nobody has ever observed holding and which
        used to make a correct solution REFUTED for its ordering.

        **One result per sub-answer**, not per claim, because the question is
        whether the *item* was answered: a sub-answer nothing claims is a gap in
        the solution, and reporting it needs a row of its own. They combine under
        D3 at reporting time; combining here would hide which sub-answer failed.

        Note the scope of "ordering" here. It is between *distinct* sub-answers.
        **Within** one multi-valued answer, eigenvalues are still compared up to
        ordering, as §2.7.3 requires --- two different rules that would be wrong
        at the other's level.
        """
        if not references:
            return ()

        claims_by_sub, structural = self._pair_claims(step, references)
        if structural is not None:
            return (
                self._result(
                    step.claims[0].claim_id if step.claims else f"step-{step.step_index}",
                    structural,
                    step_index=step.step_index,
                    elapsed_ms=0.0,
                ),
            )

        results = []
        for index, reference in enumerate(references):
            started = time.perf_counter()
            matching = claims_by_sub.get(index, [])
            identifier = matching[0].claim_id if matching else f"step-{step.step_index}-sub{index}"

            if not matching:
                # Nothing answers this sub-answer. That is a gap in the solution
                # --- unless the reference could not have been checked anyway, in
                # which case the gap says nothing.
                verdict = (
                    abstained(
                        AbstentionReason.UNPARSEABLE,
                        f"sub-answer {index} is not reducible to a checkable form, so a "
                        "missing claim for it is not evidence about the solution",
                    )
                    if reference.kind is ReferenceKind.OPAQUE
                    else refuted(f"no claim answers sub-answer {index} of this item")
                )
            elif len(matching) > 1:
                verdict = abstained(
                    AbstentionReason.UNPARSEABLE,
                    f"{len(matching)} claims declare themselves answers to sub-answer "
                    f"{index}; which one to check is not stated, and picking would be a "
                    "guess about the emission rather than about the mathematics",
                )
            else:
                read = self._read(matching[0])
                verdict = (
                    read
                    if isinstance(read, Verdict)
                    else check_claim_against_reference(
                        read,
                        reference,
                        tolerance=self.budgets.tolerance,
                        seconds=self.budgets.seconds,
                        max_entries=self.budgets.max_entries,
                    )
                )
            results.append(
                self._result(
                    identifier,
                    verdict,
                    step_index=step.step_index,
                    elapsed_ms=(time.perf_counter() - started) * 1000.0,
                )
            )
        return tuple(results)

    def _pair_claims(
        self, step: SolutionStep, references: Sequence[ReferenceAnswer]
    ) -> tuple[dict[int, list[FormalClaim]], Verdict | None]:
        """Group the step's claims by the sub-answer each declares it answers.

        Returns the grouping, or a verdict that ends the check because the
        *emission* is unusable rather than because an answer is wrong. Those are
        different findings and only the second says anything about the solution.
        """
        unambiguous = len(references) == 1 and len(step.claims) == 1
        if unambiguous:
            return {0: [step.claims[0]]}, None

        grouped: dict[int, list[FormalClaim]] = {}
        undeclared: list[str] = []
        out_of_range: list[str] = []
        for claim in step.claims:
            read = self._read(claim)
            declared = None if isinstance(read, Verdict) else read.sub_answer
            if declared is None:
                undeclared.append(claim.claim_id)
                continue
            if declared >= len(references):
                out_of_range.append(f"{claim.claim_id}->{declared}")
                continue
            grouped.setdefault(declared, []).append(claim)

        if undeclared:
            return grouped, abstained(
                AbstentionReason.UNPARSEABLE,
                f"the item has {len(references)} sub-answers and the final step asserts "
                f"{len(step.claims)} claims, but {len(undeclared)} of them do not say which "
                f"sub-answer they answer ({', '.join(undeclared[:3])}). Pairing them by "
                "position would assume an emission order nobody has measured (D34)",
            )
        if out_of_range:
            return grouped, abstained(
                AbstentionReason.UNPARSEABLE,
                f"claims point at sub-answers this item does not have "
                f"({', '.join(out_of_range[:3])}; it has {len(references)}), so the "
                "declaration is inconsistent with the item rather than wrong about it",
            )
        return grouped, None

    # -- the agent face -----------------------------------------------------

    def tool_spec(self) -> ToolSpec:
        """Describe this verifier as a tool the agent may call.

        The schema is deliberately thin: one claim object, described by its kind.
        Enumerating every operand shape here would duplicate ``schema.py`` in a
        second place that could drift, and the envelope's own validation already
        produces a message precise enough for the agent to act on.
        """
        return ToolSpec(
            name=_TOOL_NAME,
            description=(
                "Check one formalised mathematical claim with a computer algebra "
                "system. Returns verified, refuted, abstained or error. Abstained "
                "means the claim could not be decided --- it is not evidence that "
                "the claim is wrong. Supported kinds: "
                + ", ".join(sorted(k.value for k in self.supported_claim_kinds))
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "claim_id": {
                        "type": "string",
                        "description": "identifier echoed back in the result",
                    },
                    "claim": {
                        "type": "object",
                        "description": (
                            "the claim envelope: kind, field, symbols and the operands "
                            "that kind requires"
                        ),
                    },
                },
                "required": ["claim_id", "claim"],
            },
        )

    def invoke(self, arguments: Mapping[str, Any]) -> ToolResult:
        """Execute one tool call. Never raises.

        A malformed call comes back as ``succeeded=False`` with a message the
        agent can act on, because aborting the trajectory would remove exactly
        the recovery behaviour RQ2 exists to measure.
        """
        started = time.perf_counter()
        provenance = self._provenance()

        def failure(message: str) -> ToolResult:
            return ToolResult(
                tool_name=_TOOL_NAME,
                succeeded=False,
                content=message,
                error=message,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                provenance=provenance,
            )

        claim_id = arguments.get("claim_id")
        if not isinstance(claim_id, str) or not claim_id:
            return failure("claim_id is required and must be a non-empty string")
        payload = arguments.get("claim")
        if not isinstance(payload, Mapping):
            return failure("claim is required and must be an object")

        try:
            envelope = ClaimEnvelope.model_validate(dict(payload))
        except ValidationError as exc:
            return failure(f"the claim does not fit any kind's shape: {exc}")
        except Exception as exc:
            return failure(f"the claim could not be read: {type(exc).__name__}: {exc}")

        try:
            verdict = verify_claim(envelope, self.budgets)
        except Exception as exc:
            return failure(f"the verifier failed: {type(exc).__name__}: {exc}")

        elapsed = (time.perf_counter() - started) * 1000.0
        return ToolResult(
            tool_name=_TOOL_NAME,
            succeeded=True,
            content=f"{verdict.outcome.value}: {verdict.detail}",
            payload={
                "claim_id": claim_id,
                "outcome": verdict.outcome.value,
                "abstention_reason": (
                    verdict.abstention_reason.value if verdict.abstention_reason else None
                ),
                "detail": verdict.detail,
            },
            latency_ms=elapsed,
            provenance=provenance,
        )

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        return (
            f"SympyVerifier(tolerance={self.budgets.tolerance!r}, "
            f"seconds={self.budgets.seconds!r}, max_entries={self.budgets.max_entries!r})"
        )
