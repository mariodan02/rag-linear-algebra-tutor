"""Hostile bodies from the endpoint: every one a `BackendError`, none a surprise.

This is the module that parses JSON from a server nobody in this project
controls, and it had 31 tests of which two concerned malformed input. The sweep
below feeds it twenty-five shapes a real endpoint can produce when it goes wrong
--- a bare list, an error object where a completion belongs, multimodal content
parts, a token count that is a string --- and asserts two things about each.

**Only `BackendError`.** Any other exception type escapes the caller's `except
BackendError`, and in the generator that means a phase-B failure propagates out
of `solve` instead of being counted as `unreachable`: prose already generated is
discarded and the harness records a generation failure that did not happen. That
is a defect this repository already had once, recorded in
`PromptedSolutionGenerator._ask`.

**Nothing accepted that only looks valid.** The shapes that are accepted are
accepted deliberately, and the test says which and why, because "the parser did
not raise" is not the same as "the parser understood".

The sweep found no defect. It is here so that stays true.
"""

from __future__ import annotations

from typing import Any

import pytest

from linalg_rag.models.chat_backend import BackendError, ChatCompletionsBackend
from linalg_rag.protocols import ChatMessage, GenerationParams, MessageRole

SOUND = {"choices": [{"message": {"content": "x"}}]}

#: Bodies that must be refused, with the reason each is not answerable.
REFUSED: dict[str, Any] = {
    "a list instead of an object": [],
    "a bare string": "ok",
    "null": None,
    "a number": 42,
    "an empty object": {},
    "choices null": {"choices": None},
    "choices empty": {"choices": []},
    "choices a string": {"choices": "x"},
    "a choice that is not an object": {"choices": [1]},
    "no message": {"choices": [{}]},
    "message null": {"choices": [{"message": None}]},
    "no content": {"choices": [{"message": {}}]},
    "content null": {"choices": [{"message": {"content": None}}]},
    "content a number": {"choices": [{"message": {"content": 7}}]},
    # The shape a multimodal server returns. Refused rather than flattened: this
    # backend requests no parts, so anything else is a response nobody asked for.
    "content as parts": {"choices": [{"message": {"content": [{"type": "text", "text": "x"}]}}]},
    "an error object where a completion belongs": {"error": {"message": "rate limited"}},
}

#: Bodies that are accepted, and the reason each is not a defect.
ACCEPTED: dict[str, Any] = {
    "a negative token count": {**SOUND, "usage": {"prompt_tokens": -5}},
    "usage as a string": {**SOUND, "usage": "molti"},
    "a fractional token count": {**SOUND, "usage": {"prompt_tokens": 1.5}},
    "finish_reason as a number": {"choices": [{"message": {"content": "x"}, "finish_reason": 9}]},
    "a served model that differs from the one asked for": {**SOUND, "model": "altro-modello"},
    "a served model that is not a string": {**SOUND, "model": 1},
    "empty content": {"choices": [{"message": {"content": ""}}]},
    "unknown extra fields": {**SOUND, "sconosciuto": {"a": 1}},
    "several choices": {
        "choices": [{"message": {"content": "primo"}}, {"message": {"content": "b"}}]
    },
}


def backend(body: Any) -> ChatCompletionsBackend:
    def transport(url: str, headers: Any, request: bytes, timeout: float) -> Any:
        return body

    return ChatCompletionsBackend(base_url="http://endpoint/v1", model_id="m", transport=transport)


def ask(body: Any) -> Any:
    messages = (ChatMessage(role=MessageRole.USER, content="ciao"),)
    return backend(body).generate(messages, GenerationParams())


class TestEveryMalformedBodyIsABackendError:
    @pytest.mark.parametrize("name", sorted(REFUSED))
    def test_it_refuses_with_the_one_exception_callers_catch(self, name: str) -> None:
        try:
            ask(REFUSED[name])
        except BackendError:
            return
        except Exception as unexpected:
            pytest.fail(
                f"{name}: raised {type(unexpected).__name__}, which escapes every "
                "`except BackendError` in the callers. In the generator that turns a "
                "phase-B failure into a lost solution rather than a counted one."
            )
        pytest.fail(f"{name}: accepted a body it cannot have understood")

    @pytest.mark.parametrize("name", sorted(REFUSED))
    def test_the_refusal_says_what_was_wrong(self, name: str) -> None:
        with pytest.raises(BackendError) as raised:
            ask(REFUSED[name])
        assert str(raised.value).strip(), f"{name}: refused without a message"


class TestWhatIsAcceptedIsAcceptedOnPurpose:
    @pytest.mark.parametrize("name", sorted(ACCEPTED))
    def test_it_is_accepted(self, name: str) -> None:
        assert ask(ACCEPTED[name]).text is not None

    def test_an_unusable_token_count_is_undefined_and_not_zero(self) -> None:
        """D7 at the wire: a negative or non-integer count is a server saying
        something impossible, and `None` says nobody knows. Zero would be a
        measurement, and a cost figure would silently include it."""
        for body in (
            {**SOUND, "usage": {"prompt_tokens": -5}},
            {**SOUND, "usage": {"prompt_tokens": 1.5}},
            {**SOUND, "usage": "molti"},
        ):
            assert ask(body).usage.prompt_tokens is None

    def test_a_served_model_is_recorded_and_never_promoted(self) -> None:
        """A mismatch is a fact for the manifest, not grounds to refuse: servers
        legitimately answer with a path or a different casing. What must not
        happen is the served *name* replacing the pinned revision, which once
        threw away a `Q4_K_M-sha256:...` pin and called it provenance."""
        response = ask({**SOUND, "model": "altro-modello"})
        parameters = response.provenance.parameters
        assert parameters["served_model"] == "altro-modello"
        assert response.provenance.model_version is None

    def test_a_nonsense_finish_reason_becomes_none(self) -> None:
        assert (
            ask({"choices": [{"message": {"content": "x"}, "finish_reason": 9}]}).finish_reason
            is None
        )

    def test_the_first_choice_is_the_answer(self) -> None:
        """The request never sends `n`, so a server answering with several has
        answered a question this backend did not put."""
        assert ask(ACCEPTED["several choices"]).text == "primo"

    def test_empty_content_is_a_reply_and_the_caller_judges_it(self) -> None:
        """Not refused here: an empty completion is a real answer, and the layer
        that knows what a reply should contain is the one that reads it ---
        `_reply_object` counts it as malformed, which is where it belongs."""
        assert ask({"choices": [{"message": {"content": ""}}]}).text == ""
