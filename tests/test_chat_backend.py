"""The chat-completions backend, driven without a server.

`transport` is injected, so these exercise the request that would go out and the
parsing of what comes back. A test that needed a live endpoint would be skipped
on every machine, which is the same as not having the test.
"""

from __future__ import annotations

import io
import json
from collections.abc import Mapping
from typing import Any

import pytest

from linalg_rag.models.chat_backend import BackendError, ChatCompletionsBackend
from linalg_rag.protocols import ChatMessage, GenerationParams, LLMBackend, MessageRole, ToolSpec


def _reply(content: str = "ok", **extra: Any) -> dict[str, Any]:
    return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}], **extra}


class _Recorder:
    """A transport that records the call and returns a canned reply."""

    def __init__(self, reply: Any) -> None:
        self.reply = reply
        self.url: str | None = None
        self.headers: Mapping[str, str] = {}
        self.payload: dict[str, Any] = {}
        self.timeout_s: float | None = None
        self.calls = 0
        #: Number of failures before the canned reply starts coming back.
        self.clear_after: int | None = None

    def __call__(self, url: str, headers: Mapping[str, str], body: bytes, timeout_s: float) -> Any:
        self.url = url
        self.headers = headers
        self.payload = json.loads(body.decode("utf-8"))
        self.timeout_s = timeout_s
        self.calls += 1
        if isinstance(self.reply, BackendError):
            if self.clear_after is None or self.calls <= self.clear_after:
                raise self.reply
            return _reply()
        return self.reply


def _backend(reply: Any = None, **kwargs: Any) -> tuple[ChatCompletionsBackend, _Recorder]:
    recorder = _Recorder(_reply() if reply is None else reply)
    backend = ChatCompletionsBackend(
        base_url=kwargs.pop("base_url", "http://localhost:8080/v1"),
        model_id=kwargs.pop("model_id", "some-open-weight-model"),
        transport=recorder,
        **kwargs,
    )
    return backend, recorder


_MESSAGES = (ChatMessage(role=MessageRole.USER, content="hello"),)


class TestItSatisfiesTheProtocol:
    def test_it_is_an_llm_backend(self) -> None:
        backend, _ = _backend()
        assert isinstance(backend, LLMBackend)

    def test_context_window_is_none_unless_declared(self) -> None:
        """RQ4 reads this as an experimental parameter (D46).

        Asking the server would put a number nobody wrote down into a result, so
        an undeclared window is `None` and RQ4 simply cannot use the backend.
        """
        backend, _ = _backend()
        assert backend.context_window_tokens is None


class TestTheRequest:
    def test_it_posts_to_the_configured_endpoint(self) -> None:
        backend, recorder = _backend(base_url="http://elsewhere:1234/v1/")
        backend.generate(_MESSAGES, GenerationParams())
        assert recorder.url == "http://elsewhere:1234/v1/chat/completions"

    def test_only_the_parameters_that_were_set_are_sent(self) -> None:
        """A server that rejects unknown fields must not meet defaults nobody asked for."""
        backend, recorder = _backend()
        backend.generate(_MESSAGES, GenerationParams(temperature=0.0, seed=7))
        assert recorder.payload["temperature"] == 0.0
        assert recorder.payload["seed"] == 7
        assert "top_p" not in recorder.payload
        assert "max_tokens" not in recorder.payload

    def test_what_was_sent_is_echoed_into_provenance(self) -> None:
        """The manifest records what went on the wire."""
        backend, _ = _backend()
        response = backend.generate(_MESSAGES, GenerationParams(temperature=0.2, seed=3))
        parameters = response.provenance.parameters
        assert parameters["temperature"] == 0.2
        assert parameters["seed"] == 3

    def test_the_timeout_reaches_the_transport(self) -> None:
        """It used to sit in the config hash and never touch the socket.

        A wedged server then hung a run forever under a parameter that read as
        honoured, which is the failure this backend's docstring forbids.
        """
        backend, recorder = _backend(timeout_s=7.5)
        backend.generate(_MESSAGES, GenerationParams())
        assert recorder.timeout_s == 7.5

    def test_retries_are_off_unless_configured(self) -> None:
        """How often to re-ask a model is an experimental decision, not HTTP."""
        backend, recorder = _backend()
        recorder.reply = BackendError("503", transient=True)
        with pytest.raises(BackendError):
            backend.generate(_MESSAGES, GenerationParams())
        assert recorder.calls == 1

    def test_a_configured_retry_re_asks_on_a_transient_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The 503 that ended the first live run: the endpoint was saturated."""
        monkeypatch.setattr("linalg_rag.models.chat_backend.time.sleep", lambda _: None)
        backend, recorder = _backend(retries=2)
        recorder.reply = BackendError("503 ResourceExhausted", transient=True)
        with pytest.raises(BackendError):
            backend.generate(_MESSAGES, GenerationParams())
        assert recorder.calls == 3

    def test_a_permanent_failure_is_not_re_asked(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A rejected key answers 401 now and 401 in four seconds.

        Re-sending it delays the error without changing it, and the delay is
        what a reader would then have to diagnose.
        """
        monkeypatch.setattr("linalg_rag.models.chat_backend.time.sleep", lambda _: None)
        backend, recorder = _backend(retries=5)
        recorder.reply = BackendError("401 Unauthorized", transient=False)
        with pytest.raises(BackendError):
            backend.generate(_MESSAGES, GenerationParams())
        assert recorder.calls == 1

    def test_a_transient_failure_that_clears_returns_the_answer(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("linalg_rag.models.chat_backend.time.sleep", lambda _: None)
        backend, recorder = _backend(retries=3)
        recorder.reply = BackendError("503", transient=True)
        recorder.clear_after = 2  # succeeds on the third attempt
        assert backend.generate(_MESSAGES, GenerationParams()).text == "ok"
        assert recorder.calls == 3

    def test_tools_are_refused_rather_than_dropped(self) -> None:
        """An agent must never believe it had tools it never had."""
        backend, _ = _backend()
        tool = ToolSpec(name="verify", description="check a claim", input_schema={})
        with pytest.raises(BackendError, match="supports_tool_calls"):
            backend.generate(_MESSAGES, GenerationParams(), tools=[tool])

    def test_an_empty_conversation_is_refused(self) -> None:
        backend, _ = _backend()
        with pytest.raises(BackendError):
            backend.generate((), GenerationParams())


class TestSecrets:
    def test_the_config_carries_the_variable_name_not_the_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SOME_LOCAL_KEY", "s3cret")
        backend, recorder = _backend(api_key_env="SOME_LOCAL_KEY")
        backend.generate(_MESSAGES, GenerationParams())
        assert recorder.headers["Authorization"] == "Bearer s3cret"

    def test_the_key_never_reaches_the_config_hash(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The hash is written to disk; a secret inside it would be published."""
        monkeypatch.setenv("SOME_LOCAL_KEY", "s3cret")
        backend, _ = _backend(api_key_env="SOME_LOCAL_KEY")
        response = backend.generate(_MESSAGES, GenerationParams())
        assert "s3cret" not in json.dumps(backend._params)
        assert "s3cret" not in response.provenance.config_hash

    def test_an_unset_variable_fails_loudly(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("SOME_LOCAL_KEY", raising=False)
        backend, _ = _backend(api_key_env="SOME_LOCAL_KEY")
        with pytest.raises(BackendError, match="unset"):
            backend.generate(_MESSAGES, GenerationParams())


class TestTheResponse:
    def test_it_reads_the_completion(self) -> None:
        backend, _ = _backend(_reply("a judgement"))
        assert backend.generate(_MESSAGES, GenerationParams()).text == "a judgement"

    def test_usage_is_read_when_present(self) -> None:
        backend, _ = _backend(_reply(usage={"prompt_tokens": 12, "completion_tokens": 4}))
        usage = backend.generate(_MESSAGES, GenerationParams()).usage
        assert (usage.prompt_tokens, usage.completion_tokens) == (12, 4)

    def test_the_served_name_never_overwrites_the_pin(self) -> None:
        """The endpoint reports a model *name*, not a revision.

        Promoting it to `model_version` replaced a digest of the weights with
        the name we already knew, discarding the only precise thing in the
        record while looking like provenance.
        """
        backend, _ = _backend(
            _reply(model="llama-3-8b-instruct"), model_version="Q4_K_M-sha256:9f2c"
        )
        response = backend.generate(_MESSAGES, GenerationParams())
        assert response.provenance.model_version == "Q4_K_M-sha256:9f2c"
        assert response.provenance.parameters["served_model"] == "llama-3-8b-instruct"

    def test_a_served_model_that_is_not_the_configured_one_is_recorded(self) -> None:
        """Recorded, not raised: servers answer with paths and other casings.

        What must not happen is a run asking for one model, being served
        another, and its manifest saying nothing.
        """
        backend, _ = _backend(_reply(model="something-else"), model_id="asked-for-this")
        parameters = backend.generate(_MESSAGES, GenerationParams()).provenance.parameters
        assert parameters["served_model_matches_config"] is False

    def test_the_match_is_unknown_when_the_endpoint_reports_nothing(self) -> None:
        backend, _ = _backend(model_version="config-pin")
        response = backend.generate(_MESSAGES, GenerationParams())
        assert response.provenance.model_version == "config-pin"
        assert response.provenance.parameters["served_model_matches_config"] is None

    @pytest.mark.parametrize(
        "raw",
        [
            [],
            {"choices": []},
            {"choices": [{"message": {}}]},
            {"choices": [{"message": {"content": 42}}]},
            {"choices": ["not an object"]},
        ],
        ids=["not-an-object", "no-choices", "no-content", "content-not-a-string", "choice-not-obj"],
    )
    def test_an_unhandled_shape_raises_rather_than_returning_empty_text(self, raw: Any) -> None:
        """An empty completion is indistinguishable from a model that said nothing."""
        backend, _ = _backend(raw)
        with pytest.raises(BackendError):
            backend.generate(_MESSAGES, GenerationParams())


class TestConstruction:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"base_url": "", "model_id": "m"},
            {"base_url": "http://x/v1", "model_id": ""},
            {"base_url": "http://x/v1", "model_id": "m", "context_window_tokens": 0},
            {"base_url": "http://x/v1", "model_id": "m", "retries": -1},
            # `urlopen` honours file://, so this would read a local file and
            # present it as a model's answer.
            {"base_url": "file:///etc/passwd", "model_id": "m"},
            {"base_url": "ftp://host/x", "model_id": "m"},
        ],
        ids=[
            "no-url",
            "no-model-id",
            "non-positive-window",
            "negative-retries",
            "file-scheme",
            "ftp-scheme",
        ],
    )
    def test_it_refuses_an_incomplete_configuration(self, kwargs: Any) -> None:
        with pytest.raises(ValueError):
            ChatCompletionsBackend(**kwargs)


class TestTheSecondReviewRound:
    """One test per defect the second pass over this file found."""

    def test_a_non_json_answer_is_a_backend_error(self) -> None:
        """A proxy answers 200 with HTML.

        Decoding it raised `JSONDecodeError`, which is not a `BackendError`, so
        it escaped the contract this module documents and skipped the retry
        path with it.
        """
        import urllib.request

        class _Response(io.BytesIO):
            def __enter__(self) -> io.BytesIO:
                return self

            def __exit__(self, *exc: object) -> bool:
                return False

        def _urlopen(request: object, timeout: float | None = None) -> io.BytesIO:
            return _Response(b"<html>502 Bad Gateway</html>")

        backend = ChatCompletionsBackend(base_url="http://x/v1", model_id="m")
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(urllib.request, "urlopen", _urlopen)
            with pytest.raises(BackendError, match="did not answer JSON"):
                backend.generate(_MESSAGES, GenerationParams())

    @pytest.mark.parametrize("field", ["model", "messages"])
    def test_extra_may_not_rename_the_request(self, field: str) -> None:
        """`extra={"model": ...}` changed the model on the wire while the
        provenance record went on naming the configured one --- a number
        attributed to a model that never answered."""
        backend, _ = _backend()
        with pytest.raises(BackendError, match="identify the request"):
            backend.generate(_MESSAGES, GenerationParams(extra={field: "something else"}))

    def test_extra_still_reaches_a_server_specific_knob(self) -> None:
        backend, recorder = _backend()
        backend.generate(_MESSAGES, GenerationParams(extra={"repeat_penalty": 1.1}))
        assert recorder.payload["repeat_penalty"] == 1.1

    def test_a_message_carrying_tool_metadata_is_refused(self) -> None:
        """This backend serialises neither field, so it would be dropped."""
        backend, _ = _backend()
        message = ChatMessage(role=MessageRole.TOOL, content="result", tool_call_id="call_1")
        with pytest.raises(BackendError, match="tool metadata"):
            backend.generate((message,), GenerationParams())


class TestTheUrlTheFirstLiveCallGot404On:
    """`base_url` carries the version prefix; this appends the rest.

    The first request ever sent by this backend went to
    `/v1/v1/chat/completions` and came back 404, because the constant appended
    here repeated a prefix every provider's documented `base_url` already
    contains.
    """

    def test_the_version_prefix_is_not_repeated(self) -> None:
        backend, recorder = _backend(base_url="https://integrate.api.nvidia.com/v1")
        backend.generate(_MESSAGES, GenerationParams())
        assert recorder.url == "https://integrate.api.nvidia.com/v1/chat/completions"

    def test_a_base_url_without_a_version_is_refused_with_the_fix_in_the_message(
        self,
    ) -> None:
        """Refused rather than repaired.

        Appending a missing `/v1` silently would make two different configs
        behave identically and leave the manifest describing a URL nobody wrote.
        """
        with pytest.raises(ValueError, match=r"integrate\.api\.nvidia\.com/v1"):
            ChatCompletionsBackend(base_url="https://integrate.api.nvidia.com", model_id="m")

    def test_a_local_server_url_is_accepted(self) -> None:
        """llama.cpp, vLLM and Ollama all document a `/v1` base URL too."""
        backend, recorder = _backend(base_url="http://localhost:11434/v1")
        backend.generate(_MESSAGES, GenerationParams())
        assert recorder.url == "http://localhost:11434/v1/chat/completions"


class TestTheTimeoutThatEscapedTheContract:
    """A read that times out after the connection opened raises `TimeoutError`.

    Not wrapped in `URLError`, so it escaped as itself: outside the contract
    this module documents, and past the retry path --- which is where the most
    transient failure of all belongs. Found by a comparison run against a live
    endpoint, not by a test.
    """

    def test_it_becomes_a_transient_backend_error(self) -> None:
        import urllib.request

        def _urlopen(request: object, timeout: float | None = None) -> object:
            raise TimeoutError("The read operation timed out")

        backend = ChatCompletionsBackend(base_url="http://x/v1", model_id="m", timeout_s=3.0)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(urllib.request, "urlopen", _urlopen)
            with pytest.raises(BackendError, match=r"did not answer within 3\.0s") as caught:
                backend.generate(_MESSAGES, GenerationParams())
        assert caught.value.transient is True

    def test_it_is_re_asked_when_retries_are_configured(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import urllib.request

        calls = {"n": 0}

        def _urlopen(request: object, timeout: float | None = None) -> object:
            calls["n"] += 1
            raise TimeoutError("The read operation timed out")

        monkeypatch.setattr("linalg_rag.models.chat_backend.time.sleep", lambda _: None)
        monkeypatch.setattr(urllib.request, "urlopen", _urlopen)
        backend = ChatCompletionsBackend(base_url="http://x/v1", model_id="m", retries=2)
        with pytest.raises(BackendError):
            backend.generate(_MESSAGES, GenerationParams())
        assert calls["n"] == 3
