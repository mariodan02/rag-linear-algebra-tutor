"""An ``LLMBackend`` speaking the chat-completions wire format over HTTP.

The registry key is `chat_completions`, which names a **wire protocol and not a
provider**: llama.cpp's server, vLLM, Ollama and every hosted service that
copied the same shape are reached by changing `base_url` in a config file. That
is what keeps RQ5's comparison valid --- pipeline code never learns which model
answered --- and it is why no vendor SDK is imported here.

**No new dependency.** The request is a JSON POST with no auth flow, no
streaming and no retries worth inheriting, so it goes through `urllib` from the
standard library rather than adding an HTTP client to a project whose core
dependencies are pydantic and PyYAML. `transport` is injectable, which is how
the tests exercise this without a server and without a network.

**Secrets never enter a config file.** Configs under `experiments/` are
versioned, so this takes `api_key_env` --- the *name* of an environment
variable --- and never the key. A local server usually needs neither.

**Decoding parameters are honoured or refused, never dropped** (D46). A local
runtime typically supports `temperature`, `top_p` and `seed`, and a judge that
sets them and gets them silently ignored would report a reproducibility it does
not have. Whatever was actually sent is echoed into
`LLMResponse.provenance.parameters`, which is what the manifest records.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from linalg_rag.config import canonical_hash, describe_component
from linalg_rag.models.registry import register_component
from linalg_rag.protocols import (
    ChatMessage,
    GenerationParams,
    LLMResponse,
    TokenUsage,
    ToolSpec,
)

__all__ = [
    "BackendError",
    "ChatCompletionsBackend",
    "Transport",
]

#: A function from (url, headers, body, timeout_s) to the decoded JSON response.
#: The seam exists so the suite can drive this class without a server: a test
#: that needed a live endpoint would be skipped on every machine, which is the
#: same as not having one.
#:
#: ``timeout_s`` is part of the signature rather than closed over at
#: construction because it was once neither: it sat in `__init__`, entered the
#: config hash, and never reached the socket, so a wedged server hung a run
#: forever under a parameter that read as honoured.
Transport = Callable[[str, Mapping[str, str], bytes, float], Any]

#: Appended to `base_url`. **`base_url` carries the version prefix**, which is
#: the convention every OpenAI-compatible client and every provider's
#: documentation follows --- `https://integrate.api.nvidia.com/v1`,
#: `http://localhost:11434/v1`, `http://localhost:8080/v1`. Appending
#: `/v1/chat/completions` here instead produced `/v1/v1/chat/completions` and a
#: 404 on the first live call.
_CHAT_PATH = "/chat/completions"

#: Payload fields this backend owns. `extra` may not touch them --- see
#: `_decoding_fields`.
_RESERVED_FIELDS = frozenset({"model", "messages"})


#: HTTP statuses worth asking again about. A saturated endpoint answers 503
#: (`ResourceExhausted: Worker local total request limit reached`) and succeeds
#: seconds later; a wrong key answers 401 and will answer 401 forever. Retrying
#: the second wastes a run's time and hides the cause behind a delay.
_TRANSIENT_STATUSES = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


class BackendError(RuntimeError):
    """The backend could not produce a completion.

    Raised rather than returned: an empty `LLMResponse` would flow into a
    judgement and be indistinguishable from a model that answered with nothing.
    Callers decide whether that aborts a run or records an error for one item.

    ``transient`` says whether asking again could plausibly help. It is set from
    the HTTP status where there is one, and from the nature of the failure where
    there is not: a connection that did not open is transient, a reply that was
    not JSON is not.
    """

    def __init__(self, message: str, *, transient: bool = False) -> None:
        super().__init__(message)
        self.transient = transient


def _http_transport(url: str, headers: Mapping[str, str], body: bytes, timeout_s: float) -> Any:
    request = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            payload = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:  # pragma: no cover - needs a server
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise BackendError(
            f"HTTP {exc.code} from {url}: {detail}",
            transient=exc.code in _TRANSIENT_STATUSES,
        ) from exc
    except urllib.error.URLError as exc:  # pragma: no cover - needs a network
        raise BackendError(f"could not reach {url}: {exc.reason}", transient=True) from exc
    except TimeoutError as exc:
        # A read that times out *after* the connection opened raises this
        # directly, not wrapped in URLError. It escaped as a bare TimeoutError
        # --- outside the contract this module documents, and past the retry
        # path, which is where the most transient failure of all belongs.
        raise BackendError(f"{url} did not answer within {timeout_s}s", transient=True) from exc
    except OSError as exc:  # pragma: no cover - a socket-level failure
        raise BackendError(f"could not read from {url}: {exc}", transient=True) from exc
    # A proxy or a misconfigured port answers 200 with HTML. Decoding it raised
    # `JSONDecodeError`, which is not a `BackendError` --- so it escaped the
    # contract this module documents and skipped the retry path entirely.
    try:
        return json.loads(payload)
    except json.JSONDecodeError as exc:
        raise BackendError(f"{url} did not answer JSON: {payload[:200]!r}") from exc


@register_component("llm_backend", "chat_completions")
class ChatCompletionsBackend:
    """Implements ``LLMBackend`` against a chat-completions endpoint.

    ``context_window_tokens`` is **declared, never discovered**. RQ4 treats it as
    an experimental parameter, so it belongs in the versioned config beside the
    model that has it; asking the server would put a number nobody wrote down
    inside a result. `None` is honest and means RQ4 cannot use this backend.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model_id: str,
        model_version: str | None = None,
        context_window_tokens: int | None = None,
        supports_tool_calls: bool = False,
        timeout_s: float = 120.0,
        retries: int = 0,
        api_key_env: str | None = None,
        request_fields: Mapping[str, Any] | None = None,
        transport: Transport | None = None,
    ) -> None:
        if not base_url:
            raise ValueError("base_url is required: this backend names no default endpoint")
        # `urlopen` honours file:// and ftp://, so an endpoint read from a config
        # could hand a local file back as though a model had answered it.
        if urllib.parse.urlparse(base_url).scheme not in ("http", "https"):
            raise ValueError(f"base_url must be http:// or https://, got {base_url!r}")
        # Refused rather than repaired. Silently appending a missing `/v1`, or
        # stripping a doubled one, would make two different configs behave the
        # same and leave the run's manifest describing a URL nobody wrote. The
        # message names the fix because the failure it replaces was a 404 from a
        # path the reader never typed.
        if not base_url.rstrip("/").split("/")[-1].startswith("v"):
            raise ValueError(
                f"base_url must include the API version prefix, e.g. {base_url.rstrip('/')}/v1 "
                f"--- got {base_url!r}. This backend appends {_CHAT_PATH!r} and nothing else."
            )
        if not model_id:
            raise ValueError("model_id is required and is recorded in every provenance record")
        if context_window_tokens is not None and context_window_tokens < 1:
            raise ValueError("context_window_tokens must be positive when declared")
        if retries < 0:
            raise ValueError("retries must not be negative")

        self.base_url = base_url.rstrip("/")
        self.model_id = model_id
        self.model_version = model_version
        self.context_window_tokens = context_window_tokens
        self.supports_tool_calls = supports_tool_calls
        self.timeout_s = timeout_s
        #: Off by default on purpose: how many times to re-ask a model, and how
        #: long to wait, is a decision about the experiment rather than a
        #: property of HTTP, so this backend refuses to pick one. Setting it puts
        #: the choice in the versioned config, where the manifest records it.
        self.retries = retries
        self.api_key_env = api_key_env
        #: Fields a routing endpoint needs in EVERY request, declared in the config.
        #: The case that asked for them is OpenRouter (D126): `provider` pins the
        #: upstream to one vendor with no fallback, and `require_parameters` makes
        #: it REFUSE a request it cannot honour in full instead of dropping the
        #: unsupported fields in silence --- the behaviour that excluded Gemini in
        #: D112. Absent, nothing changes: not the request, not the provenance, not
        #: the config hash, which is what lets the other RQ5 arms stand beside a
        #: commercial arm that uses it (D126, and the test that holds it).
        self.request_fields = _checked_request_fields(request_fields)
        self._transport = transport or _http_transport
        #: Everything but the transport and the secret: the config hash must not
        #: change because a test injected a different callable, and a key must
        #: never reach a hash that gets written to disk.
        self._params: dict[str, Any] = {
            "base_url": self.base_url,
            "model_id": model_id,
            "model_version": model_version,
            "context_window_tokens": context_window_tokens,
            "supports_tool_calls": supports_tool_calls,
            "timeout_s": timeout_s,
            "retries": retries,
            "api_key_env": api_key_env,
        }
        # Only when declared: a key set to `None` would change the hash of every
        # backend that never asked for it.
        if self.request_fields is not None:
            self._params["request_fields"] = self.request_fields

    # -- request ---------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key_env:
            key = os.environ.get(self.api_key_env)
            if not key:
                raise BackendError(
                    f"api_key_env names {self.api_key_env!r} but that variable is unset. "
                    "The config carries the variable's name on purpose; the key itself "
                    "must not be written into a versioned file."
                )
            headers["Authorization"] = f"Bearer {key}"
        return headers

    @staticmethod
    def _decoding_fields(params: GenerationParams) -> dict[str, Any]:
        """Translate neutral decoding parameters into wire fields.

        Only what was actually set is sent, so a server that rejects unknown
        fields is not handed defaults nobody asked for.
        """
        sent: dict[str, Any] = {}
        if params.temperature is not None:
            sent["temperature"] = params.temperature
        if params.top_p is not None:
            sent["top_p"] = params.top_p
        if params.max_output_tokens is not None:
            sent["max_tokens"] = params.max_output_tokens
        if params.stop:
            sent["stop"] = list(params.stop)
        if params.seed is not None:
            sent["seed"] = params.seed
        # Merged last so a run can reach a server-specific knob, but never over
        # the fields that identify the request: `extra={"model": ...}` renamed
        # the model on the wire while provenance went on recording the
        # configured one, which is a number attributed to a model that never
        # answered.
        reserved = _RESERVED_FIELDS & set(params.extra)
        if reserved:
            raise BackendError(
                f"GenerationParams.extra may not set {sorted(reserved)}: those fields "
                "identify the request, and overriding them here would make the "
                "provenance record describe a call that was never made."
            )
        sent.update(params.extra)
        return sent

    def generate(
        self,
        messages: Sequence[ChatMessage],
        params: GenerationParams,
        *,
        tools: Sequence[ToolSpec] | None = None,
    ) -> LLMResponse:
        if tools and not self.supports_tool_calls:
            raise BackendError(
                f"{self.model_id!r} is configured with supports_tool_calls=False but "
                f"{len(tools)} tool(s) were offered. Silently dropping them would let an "
                "agent run believe it had tools it never had."
            )
        if not messages:
            raise BackendError("no messages to send")
        # `tool_call_id` and `name` are part of a tool-calling exchange and this
        # backend serialises neither, so a message carrying them would go out
        # malformed and silently mean something else.
        carrying_tool_metadata = [
            m.role.value for m in messages if m.tool_call_id is not None or m.name is not None
        ]
        if carrying_tool_metadata:
            raise BackendError(
                f"messages with roles {carrying_tool_metadata} carry tool metadata this "
                "backend does not serialise; it would be dropped rather than sent"
            )

        decoding = self._decoding_fields(params)
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": [{"role": m.role.value, "content": m.content} for m in messages],
            **decoding,
        }
        if self.request_fields is not None:
            # Refused, not merged: whichever side won, the request would carry a
            # value the other one believes it set.
            clash = set(self.request_fields) & set(payload)
            if clash:
                raise BackendError(
                    f"request_fields and the decoding parameters both set {sorted(clash)}; "
                    "one of them would be silently overwritten"
                )
            payload.update(self.request_fields)
        body = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")

        url = f"{self.base_url}{_CHAT_PATH}"
        headers = self._headers()
        started = time.perf_counter()
        raw = self._send(url, headers, body)
        latency_ms = (time.perf_counter() - started) * 1000.0

        return self._parse(raw, decoding, latency_ms)

    def _send(self, url: str, headers: Mapping[str, str], body: bytes) -> Any:
        """One attempt, plus ``retries`` more with exponential backoff.

        The latency measured around this covers every attempt, which is the
        number a cost question wants: what the run actually waited for.
        """
        last: BackendError | None = None
        for attempt in range(self.retries + 1):
            try:
                return self._transport(url, headers, body, self.timeout_s)
            except BackendError as exc:
                last = exc
                # Only what could plausibly succeed on a second ask. Re-sending a
                # rejected key three times delays the error without changing it,
                # and the delay is what a reader would have to diagnose.
                if not exc.transient or attempt >= self.retries:
                    raise
                time.sleep(2.0**attempt)
        assert last is not None  # pragma: no cover - the loop returns or raises
        raise last

    # -- response --------------------------------------------------------

    def _parse(self, raw: Any, decoding: Mapping[str, Any], latency_ms: float) -> LLMResponse:
        if not isinstance(raw, Mapping):
            raise BackendError(
                f"expected a JSON object from the endpoint, got {type(raw).__name__}"
            )
        choices = raw.get("choices")
        if not isinstance(choices, list) or not choices:
            raise BackendError(f"response carries no choices: {str(raw)[:300]}")
        # The first, and the request never asks for more: `n` is not sent, so a
        # server answering with several has answered a question this backend did
        # not put. Taking the first is right; saying so matters because `usage`
        # would then cover every choice while the text is one of them, and a
        # cost figure read off that pair would be over the wrong denominator.
        first = choices[0]
        if not isinstance(first, Mapping):
            raise BackendError("first choice is not an object")
        message = first.get("message")
        if not isinstance(message, Mapping):
            raise BackendError("first choice carries no message object")
        content = message.get("content")
        if not isinstance(content, str):
            raise BackendError(
                "message content is not a string; this backend requests no tool calls "
                "and no multimodal parts, so anything else is an unhandled response shape"
            )

        usage_raw = raw.get("usage")
        usage = TokenUsage()
        if isinstance(usage_raw, Mapping):
            usage = TokenUsage(
                prompt_tokens=_non_negative_int(usage_raw.get("prompt_tokens")),
                completion_tokens=_non_negative_int(usage_raw.get("completion_tokens")),
            )

        #: What the endpoint reports in `model` is a model *name*, not a
        #: revision --- a chat-completions server echoes back what it was asked
        #: for, or the weight file it loaded. It is recorded as its own fact and
        #: **never promoted to `model_version`**: doing that replaced a config
        #: pin like `Q4_K_M-sha256:9f2c...` with `llama-3-8b-instruct`, throwing
        #: away the only precise thing in the record and calling it provenance.
        #:
        #: A mismatch against `model_id` is recorded rather than raised. Servers
        #: legitimately answer with a path or a different casing, so refusing
        #: would break real setups; what matters is that a run which asked for
        #: one model and was served another says so in its manifest.
        served = raw.get("model")
        served_model = served if isinstance(served, str) and served else None
        extra_facts: dict[str, Any] = {}
        if self.request_fields is not None:
            # A routing endpoint says which upstream answered; with a pinned vendor
            # and no fallback it can only be that one, and the record proves it.
            vendor = raw.get("provider")
            extra_facts["served_provider"] = vendor if isinstance(vendor, str) and vendor else None
            extra_facts["request_fields"] = self.request_fields

        return LLMResponse(
            text=content,
            finish_reason=_optional_str(first.get("finish_reason")),
            usage=usage,
            latency_ms=latency_ms,
            provenance=describe_component(
                self,
                component="llm_backend",
                config_hash=canonical_hash(self._params),
                model_id=self.model_id,
                model_version=self.model_version,
                parameters={
                    **decoding,
                    "served_model": served_model,
                    "served_model_matches_config": (
                        None if served_model is None else served_model == self.model_id
                    ),
                    **extra_facts,
                },
            ),
        )


def _checked_request_fields(fields: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """A private, deep copy of the declared fields, or the refusal of them.

    The copy is what the backend sends: a caller mutating its own dict after
    construction must not change a request the manifest already describes.
    """
    if fields is None:
        return None
    if not isinstance(fields, Mapping) or not fields:
        raise ValueError("request_fields must be a non-empty mapping when declared")
    reserved = _RESERVED_FIELDS & set(fields)
    if reserved:
        raise ValueError(
            f"request_fields may not set {sorted(reserved)}: those fields identify "
            "the request, and the provenance record would describe another call."
        )
    copied: dict[str, Any] = json.loads(json.dumps(dict(fields)))
    return copied


def _non_negative_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _optional_str(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None
