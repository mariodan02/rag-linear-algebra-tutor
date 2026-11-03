"""`request_fields`: what a routing endpoint needs in every request (D126).

The field exists for OpenRouter, which the commercial RQ5 arm reaches through:
`provider` pins the upstream vendor with no fallback, and `require_parameters`
makes the router REFUSE a request it cannot honour in full rather than drop the
unsupported fields in silence --- the behaviour D112 excluded Gemini for.

Two properties carry the file, and the second is the one the thesis leans on.
The fields reach the wire and the record. And a backend that does NOT declare
them sends exactly what it sent before the field existed, with exactly the same
provenance: that is what lets the other RQ5 arms, run at the commit before
this one, stand beside a commercial arm run at this one (D126).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import pytest

from linalg_rag.config import canonical_hash
from linalg_rag.models.chat_backend import BackendError, ChatCompletionsBackend
from linalg_rag.protocols import ChatMessage, GenerationParams, MessageRole

ROUTING = {"provider": {"order": ["openai"], "allow_fallbacks": False, "require_parameters": True}}
MESSAGES = (ChatMessage(role=MessageRole.USER, content="hello"),)


class _Recorder:
    def __init__(self, reply: Mapping[str, Any]) -> None:
        self.reply = reply
        self.body = b""

    def __call__(self, url: str, headers: Mapping[str, str], body: bytes, timeout_s: float) -> Any:
        self.body = body
        return self.reply


def _reply(**extra: Any) -> dict[str, Any]:
    return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], **extra}


def _backend(**kwargs: Any) -> tuple[ChatCompletionsBackend, _Recorder]:
    recorder = _Recorder(kwargs.pop("reply", _reply()))
    backend = ChatCompletionsBackend(
        base_url="https://router.example/api/v1",
        model_id="openai/gpt-5.2",
        transport=recorder,
        **kwargs,
    )
    return backend, recorder


PARAMS = GenerationParams(
    temperature=0.0, max_output_tokens=64, extra={"response_format": {"type": "json_object"}}
)


class TestWithoutTheFieldNothingMoves:
    """The guarantee D126's relaxed commit check rests on."""

    def test_the_request_is_byte_for_byte_what_it_was(self) -> None:
        backend, recorder = _backend()
        backend.generate(MESSAGES, PARAMS)
        # The payload the backend built before `request_fields` existed: model,
        # messages, decoding, nothing else, serialised with sorted keys.
        expected = {
            "model": "openai/gpt-5.2",
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0.0,
            "max_tokens": 64,
            "response_format": {"type": "json_object"},
        }
        assert recorder.body == json.dumps(expected, ensure_ascii=False, sort_keys=True).encode(
            "utf-8"
        )

    def test_the_config_hash_does_not_gain_a_key(self) -> None:
        backend, _ = _backend()
        assert "request_fields" not in backend._params
        assert canonical_hash(backend._params) == canonical_hash(
            {
                "base_url": "https://router.example/api/v1",
                "model_id": "openai/gpt-5.2",
                "model_version": None,
                "context_window_tokens": None,
                "supports_tool_calls": False,
                "timeout_s": 120.0,
                "retries": 0,
                "api_key_env": None,
            }
        )

    def test_the_provenance_does_not_gain_a_key_either(self) -> None:
        backend, _ = _backend(reply=_reply(provider="OpenAI"))
        parameters = backend.generate(MESSAGES, PARAMS).provenance.parameters
        assert "served_provider" not in parameters and "request_fields" not in parameters


class TestWithTheField:
    def test_the_fields_reach_the_wire(self) -> None:
        backend, recorder = _backend(request_fields=ROUTING)
        backend.generate(MESSAGES, PARAMS)
        sent = json.loads(recorder.body)
        assert sent["provider"] == ROUTING["provider"]
        assert sent["model"] == "openai/gpt-5.2" and sent["temperature"] == 0.0

    def test_the_record_says_who_answered_and_under_which_constraint(self) -> None:
        backend, _ = _backend(request_fields=ROUTING, reply=_reply(provider="OpenAI"))
        parameters = backend.generate(MESSAGES, PARAMS).provenance.parameters
        assert parameters["served_provider"] == "OpenAI"
        assert parameters["request_fields"] == ROUTING

    def test_an_absent_provider_is_recorded_as_absent_not_guessed(self) -> None:
        backend, _ = _backend(request_fields=ROUTING)
        assert backend.generate(MESSAGES, PARAMS).provenance.parameters["served_provider"] is None

    def test_the_constraint_enters_the_config_hash(self) -> None:
        # Two runs that differ only in their routing constraint are two configs.
        plain, _ = _backend()
        pinned, _ = _backend(request_fields=ROUTING)
        assert canonical_hash(plain._params) != canonical_hash(pinned._params)

    def test_a_later_change_to_the_callers_dict_does_not_reach_the_backend(self) -> None:
        fields = {"provider": {"order": ["openai"]}}
        backend, recorder = _backend(request_fields=fields)
        fields["provider"]["order"].append("azure")
        backend.generate(MESSAGES, PARAMS)
        assert json.loads(recorder.body)["provider"]["order"] == ["openai"]


class TestWhatItRefuses:
    @pytest.mark.parametrize("field", ["model", "messages"])
    def test_the_fields_that_identify_the_request(self, field: str) -> None:
        with pytest.raises(ValueError, match="identify"):
            _backend(request_fields={field: "x"})

    def test_an_empty_mapping(self) -> None:
        with pytest.raises(ValueError):
            _backend(request_fields={})

    def test_a_field_the_decoding_parameters_also_set(self) -> None:
        # Whichever side won, the request would carry a value the other side
        # believes it set.
        backend, _ = _backend(request_fields={"temperature": 1.0})
        with pytest.raises(BackendError, match="overwritten"):
            backend.generate(MESSAGES, PARAMS)


class TestAgainstTheBackendTheOtherArmsRanOn:
    """The literal comparison: the module as it was at 280b786, read from git.

    The other RQ5 arms ran on that file. If this commit's backend, given the same
    inputs and no `request_fields`, sends the same bytes and records the same
    provenance, then the difference between the commits cannot have reached
    those arms --- which is what D126's relaxed check assumes. A clone without
    that commit, or without git, cannot compare, and says so by skipping.
    """

    BEFORE = "280b786"

    def _old_module(self, tmp_path: Any) -> Any:
        import importlib.util
        import shutil
        import subprocess
        import sys

        if shutil.which("git") is None:
            pytest.skip("git is not available")
        shown = subprocess.run(
            ["git", "show", f"{self.BEFORE}:src/linalg_rag/models/chat_backend.py"],
            capture_output=True,
            text=True,
            check=False,
        )
        if shown.returncode != 0:
            pytest.skip(f"commit {self.BEFORE} is not in this clone")
        path = tmp_path / "chat_backend_before.py"
        # The old module registers itself under the same component name; the
        # registry refuses a second registration, so the decorator is disarmed.
        path.write_text(
            shown.stdout.replace('@register_component("llm_backend", "chat_completions")\n', ""),
            encoding="utf-8",
        )
        spec = importlib.util.spec_from_file_location("chat_backend_before", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module

    def test_same_request_bytes_and_same_provenance(self, tmp_path: Any) -> None:
        old = self._old_module(tmp_path)
        reply = _reply(provider="SomeRouter", model="served-name", usage={"prompt_tokens": 3})
        common = {
            "base_url": "http://127.0.0.1:8000/v1",
            "model_id": "meta-llama/Llama-3.3-70B-Instruct",
            "model_version": "6f6073b4",
            "timeout_s": 600.0,
            "retries": 3,
        }
        old_recorder, new_recorder = _Recorder(reply), _Recorder(reply)
        before = old.ChatCompletionsBackend(**common, transport=old_recorder)
        after = ChatCompletionsBackend(**common, transport=new_recorder)
        answer_before = before.generate(MESSAGES, PARAMS)
        answer_after = after.generate(MESSAGES, PARAMS)
        assert new_recorder.body == old_recorder.body
        assert canonical_hash(after._params) == canonical_hash(before._params)
        assert answer_after.provenance.parameters == answer_before.provenance.parameters
        assert answer_after.provenance.config_hash == answer_before.provenance.config_hash
