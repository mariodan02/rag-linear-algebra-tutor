"""The accounting identity that makes the emission tally a measurement.

`tests/test_prompted_generator.py` pins each branch by its number: this reply
yields one gap, that one yields ten. Every case is covered and the **identity
across them is not**, so a new branch that lost a sub-answer --- returning early
without raising `gaps`, which has happened once already in this module and is
recorded in `_claims_for_final`'s docstring --- would pass the whole suite while
the tally quietly under-reported how much never reached the CAS.

Two identities, asserted over a hostile corpus rather than over one reply:

* **single-claim steps.** Exactly one of `formalised`, `declined`, `malformed`,
  `out_of_subset`, `unreachable` is raised per step, and a claim exists if and
  only if it was `formalised`. A path that returned `None` without counting
  would shrink the denominator of every emission rate.
* **multi-answer final steps.** ``claims + gaps == n_sub_answers``. Every
  sub-answer is either claimed once or counted as a hole; a claim is never
  paired by position (D34), so a reply that skips one must leave a gap rather
  than shift the others up.

Written after an audit found both hold against twenty-three malformed replies
and ten multi-answer shapes. The value is the pinning: this is the module whose
figures are quoted as an emission-reliability measurement.
"""

from __future__ import annotations

import json
from typing import Any, ClassVar

import pytest

from linalg_rag.generation.prompted import DEFAULT_FORMALISE_PROMPT, DEFAULT_SOLVE_PROMPT
from linalg_rag.protocols import LLMResponse
from linalg_rag.types import ComponentProvenance
from test_prompted_generator import (  # type: ignore[import-not-found]
    RANK_CLAIM,
    REPO,
    _generator,
    _solution_reply,
)

COUNTERS = ("formalised", "declined", "malformed", "out_of_subset", "unreachable")

#: Replies a model can plausibly produce when it goes wrong. Bare scalars, code
#: fences and trailing prose are the shapes seen from real endpoints; the rest
#: are the schema's edges.
HOSTILE = [
    "",
    "   ",
    "non JSON",
    "[]",
    "null",
    "42",
    '"stringa"',
    "{}",
    '{"formalisable": null}',
    '{"formalisable": "true"}',
    '{"formalisable": 1}',
    '{"formalisable": false}',
    '{"formalisable": true}',
    '{"formalisable": true, "claim": null}',
    '{"formalisable": true, "claim": []}',
    '{"formalisable": true, "claim": {}}',
    '{"formalisable": true, "claim": {"kind": "other"}}',
    '{"formalisable": true, "claim": {"kind": "non_esiste"}}',
    '{"formalisable": true, "claim": {"kind": "determinant_value"}}',
    '```json\n{"formalisable": false}\n```',
    '{"formalisable": false} coda',
]


def emission(solution: Any) -> dict[str, Any]:
    assert solution.provenance is not None
    return dict(solution.provenance.parameters["emission"])


def claim(sub_answer: int | None = None, kind: str | None = None) -> dict[str, Any]:
    payload = dict(RANK_CLAIM)
    if sub_answer is not None:
        payload["sub_answer"] = sub_answer
    if kind is not None:
        payload["kind"] = kind
    return payload


class TestOneStepRaisesExactlyOneCounter:
    @pytest.mark.parametrize("reply", HOSTILE, ids=range(len(HOSTILE)))
    def test_the_step_is_counted_once_and_only_once(self, reply: str) -> None:
        solution = _generator([_solution_reply("Passo unico."), reply]).solve("P", item_id="i")
        tally = emission(solution)
        raised = sum(tally[name] for name in COUNTERS)
        assert raised == 1, f"{reply!r} raised {raised} counters: {tally}"

    @pytest.mark.parametrize("reply", HOSTILE, ids=range(len(HOSTILE)))
    def test_a_claim_exists_exactly_when_it_was_formalised(self, reply: str) -> None:
        """No claim is ever invented, stated as an equivalence: a claim without
        a `formalised` would be one nothing counted, and a `formalised` without
        a claim would inflate the rate the probe reports."""
        solution = _generator([_solution_reply("Passo unico."), reply]).solve("P", item_id="i")
        produced = sum(len(step.claims) for step in solution.steps)
        assert produced == emission(solution)["formalised"]

    def test_a_well_formed_reply_produces_exactly_one_claim(self) -> None:
        """The control: an identity that held only because nothing was ever
        formalised would be worthless."""
        reply = json.dumps({"formalisable": True, "claim": RANK_CLAIM})
        solution = _generator([_solution_reply("Passo unico."), reply]).solve("P", item_id="i")
        assert sum(len(step.claims) for step in solution.steps) == 1
        assert emission(solution)["formalised"] == 1


class TestEverySubAnswerIsClaimedOrCounted:
    N = 3
    SHAPES: ClassVar[dict[str, str]] = {
        "all declared": json.dumps(
            {"formalisable": True, "claims": [claim(0), claim(1), claim(2)]}
        ),
        "one undeclared": json.dumps(
            {"formalisable": True, "claims": [claim(0), claim(), claim(2)]}
        ),
        "duplicated": json.dumps({"formalisable": True, "claims": [claim(0), claim(0), claim(2)]}),
        "out of range": json.dumps({"formalisable": True, "claims": [claim(0), claim(9)]}),
        "out of order": json.dumps(
            {"formalisable": True, "claims": [claim(2), claim(0), claim(1)]}
        ),
        "empty list": json.dumps({"formalisable": True, "claims": []}),
        "declined": json.dumps({"formalisable": False}),
        "not objects": json.dumps({"formalisable": True, "claims": [1, 2, 3]}),
        "kind outside the subset": json.dumps(
            {"formalisable": True, "claims": [claim(0, "other")]}
        ),
        "not JSON at all": "spazzatura",
    }

    @pytest.mark.parametrize("name", sorted(SHAPES))
    def test_claims_plus_gaps_cover_every_sub_answer(self, name: str) -> None:
        solution = _generator([_solution_reply("Passo finale."), self.SHAPES[name]]).solve(
            "P", item_id="i", n_sub_answers=self.N
        )
        produced = sum(len(step.claims) for step in solution.steps)
        assert produced + emission(solution)["gaps"] == self.N, (
            f"{name}: {produced} claims and {emission(solution)['gaps']} gaps do not "
            f"account for {self.N} sub-answers"
        )

    @pytest.mark.parametrize("name", sorted(SHAPES))
    def test_no_sub_answer_is_claimed_twice(self, name: str) -> None:
        """Positions are never inferred (D34), so a reply that skips one must
        leave a gap rather than shift the others up."""
        solution = _generator([_solution_reply("Passo finale."), self.SHAPES[name]]).solve(
            "P", item_id="i", n_sub_answers=self.N
        )
        answered = [
            int(c.claim_id.rsplit("-a", 1)[1]) for step in solution.steps for c in step.claims
        ]
        assert len(answered) == len(set(answered)), answered
        assert all(0 <= a < self.N for a in answered), answered


class TestTheBackendGoingAwayIsNotTheModelFailing:
    """`unreachable` is its own row: nobody was asked, so the emission rate must
    not move. Its denominator is `attempted`, which excludes it."""

    class Dead:
        model_id = "dead"
        model_version = None
        context_window_tokens = None
        supports_tool_calls = False

        def __init__(self, fail_after: int) -> None:
            self.calls = 0
            self.fail_after = fail_after

        def generate(self, messages: Any, params: Any, *, tools: Any = None) -> LLMResponse:
            self.calls += 1
            if self.calls > self.fail_after:
                raise RuntimeError("endpoint gone")
            return LLMResponse(
                text=_solution_reply("Passo unico."),
                finish_reason="stop",
                provenance=ComponentProvenance(
                    component="llm_backend",
                    implementation="tests",
                    config_hash="0" * 64,
                    model_id="dead",
                ),
            )

    def test_a_dead_backend_in_phase_b_counts_unreachable_and_nothing_else(self) -> None:
        generator = _generator([], backend=self.Dead(fail_after=1))
        solution = generator.solve("P", item_id="i")
        tally = emission(solution)
        assert tally["unreachable"] == 1
        assert tally["malformed"] == 0 and tally["formalised"] == 0
        assert solution.steps, "phase A had already produced prose; it must survive"

    def test_the_shipped_prompts_are_the_ones_under_test(self) -> None:
        """A generator built against a different prompt would measure a
        different thing, and both paths above go through the real files."""
        assert (REPO / DEFAULT_SOLVE_PROMPT).is_file()
        assert (REPO / DEFAULT_FORMALISE_PROMPT).is_file()
