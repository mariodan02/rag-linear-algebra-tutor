"""The verify turn of RQ2's third arm: the model chooses which steps the CAS checks (D120).

**Why this arm exists.** In the arm of D117 the loop verifies every step, so the
model decides what to search for and nothing else. That left out half of the
thesis's architectural claim --- retrieval *and verification* as tools under the
agent's control. Here, after each pass that writes steps, the model sees its
solution with the steps numbered and chooses which ones to send to the verifier,
possibly none. The two agentic arms differ in this choice alone, so the
difference between them is what letting the model decide changes.

**The same protocol as the search turn** (D118 §1): an action in JSON, not a
native tool call. `{"action": "verify", "steps": [2, 4]}` or `{"action": "done"}`.
A reply that is not a valid action counts as `done` --- the model not asking ---
and is counted. Numbers that name no offered step are dropped and counted too:
a repaired choice would be one the loop made for the model.

**A step not chosen does not escape the measurement.** The loop never checks it,
so the model never learns of it; the RQ2 runner formalises and checks it
afterwards, for the score only, and records that it did (D120).

**One choice per pass that writes steps.** Steps already sent to phase B in this
solution are marked and cannot be chosen again: their verdicts are known, and a
second reading could only disagree through the CAS's time budget.
"""

from __future__ import annotations

import json
import time
from collections.abc import Collection, Mapping
from typing import Any

from pydantic import Field

from linalg_rag.generation.prompted import Prompt
from linalg_rag.protocols import ChatMessage, GenerationParams, LLMBackend, MessageRole
from linalg_rag.types import FrozenModel, Solution

__all__ = ["VerifyRecord", "VerifyTurn", "VerifyTurnError", "parse_verify_action"]


class VerifyTurnError(RuntimeError):
    """The model could not be asked at all. Carries what the turn had spent (D7)."""

    def __init__(
        self,
        message: str,
        *,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        latency_ms: float,
    ) -> None:
        super().__init__(message)
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.latency_ms = latency_ms


class VerifyRecord(FrozenModel):
    """What one verify turn did: what was offered, what was chosen, what it cost."""

    #: 0-based indices of the steps the model could choose.
    offered: tuple[int, ...] = ()
    #: 0-based indices it chose, among the offered ones, in order.
    chosen: tuple[int, ...] = ()
    #: Replies that were not a valid action, read as `done` (D120).
    malformed_actions: int = Field(default=0, ge=0)
    #: Numbers in a valid `verify` that named no offered step, dropped.
    unoffered: int = Field(default=0, ge=0)
    #: `verify`, `done`, `malformed`, or `nothing_to_offer` when every step
    #: had already been checked and the model was not asked.
    stopped_by: str
    model_calls: int = Field(default=0, ge=0)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)


def parse_verify_action(text: str) -> tuple[str, list[int]] | None:
    """`("verify", numbers)`, `("done", [])`, or `None` for anything else.

    The numbers are returned as written (1-based, as the model saw them); which
    of them name an offered step is the caller's question. A `verify` whose
    `steps` is not a list of integers is not an action.
    """
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        stripped = stripped[4:] if stripped.lower().startswith("json") else stripped
    try:
        body = json.loads(stripped)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(body, Mapping):
        return None
    action = body.get("action")
    if action == "done":
        return ("done", [])
    if action == "verify":
        steps = body.get("steps")
        if isinstance(steps, list) and all(
            isinstance(n, int) and not isinstance(n, bool) for n in steps
        ):
            return ("verify", list(steps))
    return None


class VerifyTurn:
    """Asks the model, once per writing pass, which steps the verifier should check."""

    def __init__(
        self,
        *,
        backend: LLMBackend,
        prompt: Prompt,
        prompt_sha256: str,
        params: GenerationParams,
    ) -> None:
        self.backend = backend
        self.prompt = prompt
        self.params = params
        self.parameters: dict[str, Any] = {
            "verify_prompt_version": prompt.version,
            "verify_prompt_sha256": prompt_sha256,
            "protocol": "json_action",
            "choices_per_writing_pass": 1,
        }

    def choose(self, problem: str, solution: Solution, checked: Collection[int]) -> VerifyRecord:
        """The steps to send to the verifier, from one question to the model.

        `checked` are the 0-based steps already sent to phase B in this
        solution. They are shown as such and cannot be chosen. When nothing is
        left to offer the model is not asked at all.
        """
        offered = tuple(s.step_index for s in solution.steps if s.step_index not in checked)
        if not offered:
            return VerifyRecord(stopped_by="nothing_to_offer")
        started = time.perf_counter()
        messages = (
            ChatMessage(role=MessageRole.SYSTEM, content=self.prompt.as_system_message()),
            ChatMessage(role=MessageRole.USER, content=self._message(problem, solution, checked)),
        )
        try:
            response = self.backend.generate(messages, self.params)
        except Exception as exc:
            raise VerifyTurnError(
                f"the verify turn could not ask the model: {type(exc).__name__}: {exc}",
                prompt_tokens=0,
                completion_tokens=0,
                latency_ms=(time.perf_counter() - started) * 1000.0,
            ) from exc
        # What every outcome of this one question shares: what was offered and
        # what asking cost. The three outcomes below differ only in the choice.
        base = VerifyRecord(
            offered=offered,
            stopped_by="done",
            model_calls=1,
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )
        action = None if response.finish_reason == "length" else parse_verify_action(response.text)
        if action is None:
            return base.model_copy(update={"malformed_actions": 1, "stopped_by": "malformed"})
        if action[0] == "done":
            return base
        wanted = [n - 1 for n in action[1]]
        return base.model_copy(
            update={
                "chosen": tuple(dict.fromkeys(i for i in wanted if i in offered)),
                "unoffered": sum(1 for i in wanted if i not in offered),
                "stopped_by": "verify",
            }
        )

    @staticmethod
    def _message(problem: str, solution: Solution, checked: Collection[int]) -> str:
        """The problem and the numbered steps, with the ones already checked marked."""
        lines = [
            f"{step.step_index + 1}. {step.statement}"
            + ("   [gia' controllato]" if step.step_index in checked else "")
            for step in solution.steps
        ]
        return f"ESERCIZIO\n{problem.strip()}\n\nLA TUA SOLUZIONE\n" + "\n".join(lines)
