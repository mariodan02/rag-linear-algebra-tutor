"""The verify turn of RQ2's third arm (D120), with a recited model.

Pinned: what counts as a choice and what does not; that steps already checked
are neither offered nor choosable; that the model is not asked when there is
nothing left to offer; and that a reply that is not an action is counted rather
than read as a choice the model did not make.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from linalg_rag.agent.verify_turn import VerifyTurn, VerifyTurnError, parse_verify_action
from linalg_rag.generation.prompted import load_prompt
from linalg_rag.protocols import GenerationParams, LLMResponse, TokenUsage
from linalg_rag.types import ComponentProvenance, Solution, SolutionStep

REPO = Path(__file__).resolve().parent.parent
PROVENANCE = ComponentProvenance(component="t", implementation="tests", config_hash="h")


class Reciting:
    """The model's replies in order; each reports 10 prompt and 3 completion tokens."""

    def __init__(self, replies: Sequence[str], finish_reason: str = "stop") -> None:
        self.replies = list(replies)
        self.finish_reason = finish_reason
        self.sent: list[str] = []
        self.model_id = "recited"
        self.model_version: str | None = None
        self.context_window_tokens: int | None = None
        self.supports_tool_calls = False

    def generate(self, messages: Sequence[Any], params: Any, *, tools: Any = None) -> LLMResponse:
        self.sent.append(messages[-1].content)
        return LLMResponse(
            text=self.replies.pop(0),
            finish_reason=self.finish_reason,
            usage=TokenUsage(prompt_tokens=10, completion_tokens=3),
            provenance=PROVENANCE,
        )


def _turn(backend: Reciting) -> VerifyTurn:
    return VerifyTurn(
        backend=backend,  # type: ignore[arg-type]
        prompt=load_prompt(REPO / "prompts/agent/verify_turn.yaml", allow_draft=True),
        prompt_sha256="0" * 64,
        params=GenerationParams(temperature=0.0),
    )


SOLUTION = Solution(
    solution_id="s",
    item_id="x",
    steps=tuple(
        SolutionStep(step_index=i, statement=text, is_final=i == 2)
        for i, text in enumerate(["det(A) = -2.", "Il rango di A e' 2.", "A e' invertibile."])
    ),
    provenance=PROVENANCE,
)


def verify(*numbers: int) -> str:
    return json.dumps({"action": "verify", "steps": list(numbers)})


DONE = json.dumps({"action": "done"})


class TestWhatIsAChoice:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            (verify(2, 3), ("verify", [2, 3])),
            (verify(), ("verify", [])),
            (DONE, ("done", [])),
            ("```json\n" + DONE + "\n```", ("done", [])),
            (json.dumps({"action": "verify", "steps": "2"}), None),
            (json.dumps({"action": "verify", "steps": [True]}), None),
            (json.dumps({"action": "check"}), None),
            ("controllerei il passo 2", None),
        ],
    )
    def test_the_two_actions_and_nothing_else(self, text: str, expected: Any) -> None:
        assert parse_verify_action(text) == expected


class TestTheTurn:
    def test_the_chosen_steps_come_back_zero_based_and_in_order(self) -> None:
        backend = Reciting([verify(3, 1, 3)])
        record = _turn(backend).choose("P", SOLUTION, checked=set())
        assert record.chosen == (2, 0)  # duplicates dropped, order kept
        assert record.stopped_by == "verify"
        assert (record.model_calls, record.prompt_tokens, record.completion_tokens) == (1, 10, 3)
        assert "1. det(A) = -2." in backend.sent[0]

    def test_done_is_a_choice_of_nothing(self) -> None:
        record = _turn(Reciting([DONE])).choose("P", SOLUTION, checked=set())
        assert record.chosen == ()
        assert record.stopped_by == "done"

    def test_steps_already_checked_are_marked_and_cannot_be_chosen(self) -> None:
        backend = Reciting([verify(1, 2)])
        record = _turn(backend).choose("P", SOLUTION, checked={0})
        assert record.offered == (1, 2)
        assert record.chosen == (1,)
        assert record.unoffered == 1
        assert "[gia' controllato]" in backend.sent[0]

    def test_with_nothing_left_to_offer_the_model_is_not_asked(self) -> None:
        backend = Reciting([])
        record = _turn(backend).choose("P", SOLUTION, checked={0, 1, 2})
        assert record.stopped_by == "nothing_to_offer"
        assert backend.sent == []

    @pytest.mark.parametrize(
        ("reply", "finish"), [("controllerei il passo 2", "stop"), (DONE, "length")]
    )
    def test_a_reply_that_is_not_an_action_chooses_nothing_and_is_counted(
        self, reply: str, finish: str
    ) -> None:
        record = _turn(Reciting([reply], finish_reason=finish)).choose("P", SOLUTION, set())
        assert record.chosen == ()
        assert record.malformed_actions == 1
        assert record.stopped_by == "malformed"

    def test_a_model_that_cannot_be_asked_raises(self) -> None:
        class Down(Reciting):
            def generate(self, *args: Any, **kwargs: Any) -> LLMResponse:
                raise TimeoutError("did not answer")

        with pytest.raises(VerifyTurnError):
            _turn(Down([])).choose("P", SOLUTION, set())
