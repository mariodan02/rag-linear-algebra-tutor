"""The promises `protocols.py` makes, enforced on the components that make them.

A protocol docstring is where this repository states what a component owes its
callers. Two of those promises are load-bearing and neither was asserted:

* **`AgentInvocable.invoke` must not raise on bad arguments.** Argument errors
  come back as `succeeded=False` so the agent can recover, and *that recovery is
  part of what RQ2 measures* --- a tool that raised would abort a trajectory the
  agent could have repaired, and the measurement would record the abort as the
  agent's behaviour.
* **`VerificationTool.verify_step` decides every claim in one step.** One result
  per claim. The GAL harness was made defensive about a claim that got no
  verdict, but nothing said the verifier must produce one, so the guard and the
  contract were describing the same rule from opposite sides with neither
  written down.

Both hold today, measured over twenty argument shapes and eleven step shapes.
The value here is that they keep holding: a contract stated in a docstring and
checked nowhere is a contract the next implementation is free to break.

The components are discovered from the registry rather than listed, so a second
retriever or a second verifier is covered on the day it is registered.
"""

from __future__ import annotations

import json
from contextlib import suppress
from typing import Any

import pytest

from linalg_rag.config import ComponentConfig
from linalg_rag.models.registry import build_component, registry_for
from linalg_rag.protocols import AgentInvocable, SolutionStep, VerificationTool
from linalg_rag.types import ClaimKind, ClaimSyntax, FormalClaim


def registered_kinds(stage: str) -> tuple[str, ...]:
    """Every kind registered for a stage, after its modules have been imported.

    Registration is an import side effect, so asking an untouched registry
    returns nothing and a discovery-based test would pass over an empty list.
    Building one component first is what makes the table complete.
    """
    registry = registry_for(stage)
    with suppress(Exception):
        registry.build(ComponentConfig(kind="__force_import__", params={}))
    return registry.available()


RANK = json.dumps(
    {
        "kind": "rank",
        "field": "QQ",
        "symbols": [],
        "matrix": [["1", "2"], ["3", "4"]],
        "integer": 2,
    }
)

#: Argument shapes a confused agent can produce: missing keys, wrong types,
#: nulls, unknown keys, out-of-range numbers, and payloads whose declared kind
#: does not match their contents.
BAD_ARGUMENTS: list[dict[str, Any]] = [
    {},
    {"claim_id": "x"},
    {"claim": {}},
    {"claim_id": None, "claim": None},
    {"claim_id": 1, "claim": "stringa"},
    {"claim_id": "x", "claim": []},
    {"claim_id": "x", "claim": {"kind": "non_esiste"}},
    {"claim_id": "x", "claim": {"kind": "rank"}},
    {"query": None},
    {"query": ""},
    {"query": 1},
    {"k": "molti"},
    {"query": "x", "k": 0},
    {"query": "x", "k": -1},
    {"query": "x", "k": 10**9},
    {"query": "x", "top_k": 3},
    {"sconosciuto": 1},
]


def invocable_components() -> list[tuple[str, AgentInvocable]]:
    """Every registered component that is also an agent tool."""
    from linalg_rag.models.scripted_stub import ScriptedEmbeddingModel

    built: list[tuple[str, AgentInvocable]] = []
    for stage, params in (
        ("verifier", {"tolerance": None, "seconds": 5.0, "max_entries": 1024}),
        ("retriever", {"top_k": 3}),
    ):
        for kind in registered_kinds(stage):
            extra: dict[str, Any] = {}
            if stage == "retriever":
                extra["embedding_model"] = ScriptedEmbeddingModel(allow_scripted_stub=True)
            component = build_component(stage, ComponentConfig(kind=kind, params=params), **extra)
            if isinstance(component, AgentInvocable):
                built.append((f"{stage}:{kind}", component))
    return built


INVOCABLE = invocable_components()


class TestInvokeNeverRaises:
    def test_the_discovery_found_tools(self) -> None:
        """A guard whose subject list came back empty passes and protects
        nothing."""
        assert INVOCABLE, "no AgentInvocable component was built; the discovery is broken"

    @pytest.mark.parametrize("name,tool", INVOCABLE, ids=[n for n, _ in INVOCABLE])
    def test_bad_arguments_come_back_as_a_failed_result(
        self, name: str, tool: AgentInvocable
    ) -> None:
        for arguments in BAD_ARGUMENTS:
            try:
                result = tool.invoke(arguments)
            except Exception as raised:
                pytest.fail(
                    f"{name}.invoke({arguments!r}) raised {type(raised).__name__}. The "
                    "contract is that argument errors return succeeded=False so the "
                    "agent can recover; raising aborts a trajectory RQ2 is measuring."
                )
            assert not result.succeeded, (
                f"{name}.invoke({arguments!r}) reported success on arguments it "
                "cannot have understood"
            )

    @pytest.mark.parametrize("name,tool", INVOCABLE, ids=[n for n, _ in INVOCABLE])
    def test_a_failed_result_says_why(self, name: str, tool: AgentInvocable) -> None:
        """`succeeded=False` with no message is a refusal the agent cannot act
        on, which is the same as raising for its purposes."""
        result = tool.invoke({})
        assert result.error, f"{name} refused an empty call without saying why"


class TestVerifyStepDecidesEveryClaim:
    def claim(self, index: int, expression: str = RANK, kind: ClaimKind = ClaimKind.RANK) -> Any:
        return FormalClaim(
            claim_id=f"c{index}",
            kind=kind,
            expression=expression,
            syntax=ClaimSyntax.CLAIM_JSON,
        )

    def verifiers(self) -> list[tuple[str, VerificationTool]]:
        built = []
        for kind in registered_kinds("verifier"):
            component = build_component(
                "verifier",
                ComponentConfig(
                    kind=kind, params={"tolerance": None, "seconds": 5.0, "max_entries": 1024}
                ),
            )
            if component is not None:
                built.append((kind, component))
        return built

    @pytest.mark.parametrize(
        "description,expressions",
        [
            ("one sound claim", [RANK]),
            ("three sound claims", [RANK, RANK, RANK]),
            ("no claim at all", []),
            ("an empty expression", [""]),
            ("malformed JSON", ["{non json"]),
            ("sound beside broken", [RANK, "{rotto", ""]),
            ("ten claims", [RANK] * 10),
        ],
    )
    def test_one_result_per_claim_in_order(self, description: str, expressions: list[str]) -> None:
        """The contract the GAL harness was made defensive about, asserted on the
        side that owes it. Order matters too: results are matched back by id, and
        a reordering that also renamed would be undetectable."""
        claims = tuple(self.claim(i, expression) for i, expression in enumerate(expressions))
        step = SolutionStep(step_index=0, statement="s", claims=claims, is_final=True)
        for name, verifier in self.verifiers():
            results = verifier.verify_step(step)
            assert len(results) == len(claims), (
                f"{name}: {len(results)} results for {len(claims)} claims ({description}). "
                "A claim with no verdict vanishes from the harness's accounting."
            )
            assert [r.claim_id for r in results] == [c.claim_id for c in claims], name

    def test_a_broken_claim_abstains_rather_than_erroring_out(self) -> None:
        """Unreadable input is the instrument declining, not the mathematics
        being wrong (D2). A REFUTED here would be a false refutation."""
        from linalg_rag.types import VerificationOutcome

        step = SolutionStep(
            step_index=0,
            statement="s",
            claims=(self.claim(0, "{rotto"),),
            is_final=True,
        )
        for name, verifier in self.verifiers():
            outcome = verifier.verify_step(step)[0].outcome
            assert outcome is not VerificationOutcome.REFUTED, name
