"""The reader's own models: writer and judge on OpenRouter or NVIDIA, on their key.

No test here reaches a provider: the transports and the listings are stand-ins,
and the live path's models are scripted. What is tested is what the page
promises a reader:

- the reader's key is used for their question and nothing else, and the
  solver's own writer and judge are back for the next one;
- a provider on one's own key needs no access key; the cluster's models still do.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

import linalg_solver.api as api
import linalg_solver.own_models as own_models
from linalg_rag.models.chat_backend import BackendError
from linalg_rag.protocols import ChatMessage, GenerationParams, MessageRole
from linalg_solver.access import ACCESS_ENV, digest
from linalg_solver.own_models import (
    OWN_MODELS_ENV,
    ModelCatalog,
    credit,
    load_own_models,
    provider_backend,
)
from test_live import _events, _solver
from test_solver import A, _claim, _Judging, _Reciting, _steps

REPO = Path(__file__).resolve().parents[2]
SECRET = "sk-or-reader-secret"
ACCESS = "access-key-of-a-reader"


def _own() -> own_models.OwnModels:
    loaded = load_own_models(REPO)
    assert loaded is not None
    return loaded


def _openrouter() -> own_models.Provider:
    return _own().providers["openrouter"]


def _nvidia() -> own_models.Provider:
    return _own().providers["nvidia"]


def _ask(backend: Any) -> Any:
    return backend.generate([ChatMessage(role=MessageRole.USER, content="x")], GenerationParams())


class TestTheConfig:
    def test_the_default_judge_is_the_theses_on_every_provider(self) -> None:
        # D111: one fixed judge for every generator; the same model on each provider.
        judges = {p.judge for p in _own().providers.values()}
        assert judges == {"nvidia/nemotron-3-super-120b-a12b"}

    def test_openrouter_first_then_nvidia(self) -> None:
        assert list(_own().providers) == ["openrouter", "nvidia"]
        assert _openrouter().base_url == "https://openrouter.ai/api/v1"
        assert _openrouter().suggested and _openrouter().credit

    def test_nvidia_is_rqs_endpoint_and_patient_with_its_rate_limit(self) -> None:
        # RQ3 judged with Nemotron at this very endpoint.
        assert _nvidia().base_url == "https://integrate.api.nvidia.com/v1"
        # A limit in requests per minute, not in money: nothing to show, a 429 waited out.
        assert not _nvidia().credit
        assert sum(2.0**a for a in range(_nvidia().retries)) >= 60

    def test_off_unless_asked_for_by_name(self) -> None:
        assert not own_models.enabled({})
        assert own_models.enabled({OWN_MODELS_ENV: "1"})


class TestTheBackend:
    def test_the_key_goes_in_the_call_and_nowhere_else(self) -> None:
        seen: list[Mapping[str, str]] = []
        sent: list[dict[str, Any]] = []

        def transport(url: str, headers: Mapping[str, str], body: bytes, timeout: float) -> Any:
            seen.append(dict(headers))
            sent.append(json.loads(body))
            return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}

        backend = provider_backend(
            _openrouter(), "deepseek/deepseek-v3.2", SECRET, transport=transport
        )
        _ask(backend)
        assert seen[0]["Authorization"] == f"Bearer {SECRET}"
        assert sent[0]["model"] == "deepseek/deepseek-v3.2"
        assert SECRET not in json.dumps(backend._params)

    def test_each_provider_is_asked_at_its_own_endpoint(self) -> None:
        urls: list[str] = []

        def transport(url: str, headers: Mapping[str, str], body: bytes, timeout: float) -> Any:
            urls.append(url)
            return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}

        _ask(provider_backend(_nvidia(), "moonshotai/kimi-k2.6", SECRET, transport=transport))
        assert urls == ["https://integrate.api.nvidia.com/v1/chat/completions"]

    def test_no_key_no_backend(self) -> None:
        with pytest.raises(BackendError):
            provider_backend(_openrouter(), "x/y", "")

    @pytest.mark.parametrize("model", ["", "a b", "x/y\n", "../../etc", "x" * 201])
    def test_a_model_id_is_a_model_id(self, model: str) -> None:
        with pytest.raises(ValueError):
            provider_backend(_openrouter(), model, SECRET)


class TestCredit:
    def test_the_keys_limit_and_spend_and_the_accounts_balance(self) -> None:
        asked: list[tuple[str, str]] = []

        def fetch(url: str, key: str) -> Any:
            asked.append((url, key))
            if url.endswith("/key"):
                return {
                    "data": {"limit": 10, "limit_remaining": 7.5, "usage": 2.5, "usage_daily": 0.25}
                }
            return {"data": {"total_credits": 20.0, "total_usage": 4.0}}

        shown = credit(_openrouter(), SECRET, fetch)
        assert shown == {
            "limit": 10.0,
            "limit_remaining": 7.5,
            "usage": 2.5,
            "usage_daily": 0.25,
            "balance": 16.0,
        }
        assert {key for _, key in asked} == {SECRET}

    def test_a_balance_the_key_may_not_read_is_unknown_not_guessed(self) -> None:
        def fetch(url: str, key: str) -> Any:
            if url.endswith("/credits"):
                raise BackendError("HTTP 403 from OpenRouter")
            return {"data": {"limit": None, "usage": 1.0}}

        shown = credit(_openrouter(), SECRET, fetch)
        assert shown["balance"] is None and shown["limit"] is None and shown["usage"] == 1.0

    def test_a_provider_with_no_credit_to_report_is_never_asked(self) -> None:
        def fetch(url: str, key: str) -> Any:
            raise AssertionError("asked")

        with pytest.raises(BackendError):
            credit(_nvidia(), SECRET, fetch)


class TestTheModelListing:
    def test_prices_per_million_tokens_and_read_once(self) -> None:
        calls: list[str] = []

        def fetch(url: str, key: str) -> Any:
            calls.append(url)
            return {
                "data": [
                    {
                        "id": "a/b",
                        "name": "B",
                        "pricing": {"prompt": "0.000002", "completion": "0.00001"},
                    },
                    {"id": "bad id", "name": "x"},
                ]
            }

        catalog = ModelCatalog(_openrouter(), fetch)
        assert catalog.models() == [{"id": "a/b", "name": "B", "prompt": 2.0, "completion": 10.0}]
        catalog.models()
        assert len(calls) == 1

    def test_a_failed_read_keeps_the_last_good_one(self) -> None:
        replies: list[Any] = [{"data": [{"id": "a/b"}]}, BackendError("down")]

        def fetch(url: str, key: str) -> Any:
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

        catalog = ModelCatalog(_openrouter(), fetch, ttl_s=0)
        first = catalog.models()
        assert catalog.models() == first and first[0]["id"] == "a/b"


# ---------------------------------------------------------------------------
# The API, on a server that takes the reader's own models
# ---------------------------------------------------------------------------

REPLIES = [
    '{"methods": ["Determinant"]}',  # the plan (`methods.py`): one method, the ordinary solve
    _steps("Calcoliamo det(A) = -2.", "Il rango di A e' 2."),
    _claim("determinant_value", A, scalar="-2"),
    _claim("rank", A, integer=2),
]
PROBLEM = "Sia A = [[1,2],[3,4]]. Rango?"


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    """The public server: no model of its own, access keys configured, the reader's models scripted."""
    monkeypatch.delenv("LINALG_RAG_VLLM_KEY", raising=False)
    solver, own = _solver([])
    built: dict[str, list[Any]] = {"writers": [], "judges": [], "providers": []}

    def scripted(provider: Any, model: str, key: str, **__: Any) -> Any:
        built["providers"].append(provider.name)
        # The writer is asked first, then the judge (`api._readers_models`).
        if len(built["writers"]) == len(built["judges"]):
            backend: Any = _Reciting(list(REPLIES))
            built["writers"].append((model, key, backend))
        else:
            backend = _Judging()
            built["judges"].append((model, key, backend))
        backend.model_id = model
        return backend

    monkeypatch.setattr(api, "provider_backend", scripted)

    def fetch(url: str, key: str) -> Any:
        if url.endswith("/key"):
            assert key == SECRET
            return {"data": {"limit": None, "usage": 0.5, "usage_daily": 0.1}}
        if url.endswith("/credits"):
            return {"data": {"total_credits": 5.0, "total_usage": 1.25}}
        if url.startswith("https://integrate.api.nvidia.com"):
            return {"data": [{"id": "n/m", "object": "model"}]}  # no prices
        return {"data": [{"id": "x/y", "name": "Y", "pricing": {"prompt": "0", "completion": "0"}}]}

    environ = {OWN_MODELS_ENV: "1", ACCESS_ENV: digest(ACCESS)}
    library = api.Library(root=REPO, results=tmp_path, environ=environ)
    client = TestClient(api.create_app(library, builder=lambda: solver, fetch=fetch))
    for _ in range(100):  # built at start: nobody asked to warm it
        if client.get("/api/live").json()["state"] == "ready":
            break
        time.sleep(0.05)
    return client, solver, own, built


def _solve(client: TestClient, headers: Mapping[str, str] | None = None, **body: Any) -> Any:
    return client.post("/api/live/solve", json={"problem": PROBLEM, **body}, headers=headers or {})


class TestTheReadersOwnModels:
    def test_live_without_a_model_of_its_own_and_built_at_start(self, server: Any) -> None:
        client, *_ = server
        status = client.get("/api/status").json()
        assert status["mode"] == "live" and status["access_required"]
        offered = {p["name"]: p for p in status["own_models"]["providers"]}
        assert list(offered) == ["openrouter", "nvidia"]
        assert offered["nvidia"]["judge"] == "nvidia/nemotron-3-super-120b-a12b"
        assert offered["openrouter"]["credit"] and not offered["nvidia"]["credit"]
        assert client.get("/api/live").json()["state"] == "ready"

    def test_openrouter_needs_no_access_key_and_the_reader_names_both_models(
        self, server: Any
    ) -> None:
        client, _, own, built = server
        response = _solve(
            client,
            {"X-Provider-Key": SECRET},
            generator="openrouter",
            model="deepseek/deepseek-v3.2",
            judge_model="openai/gpt-6.1-terra",
        )
        assert response.status_code == 200
        name, result = _events(response.text)[-1]
        assert name == "result" and result["record"]["attempts"]
        ((writes, key, writer),) = built["writers"]
        ((judges, judge_key, judge),) = built["judges"]
        assert (writes, judges) == ("deepseek/deepseek-v3.2", "openai/gpt-6.1-terra")
        assert key == judge_key == SECRET
        assert writer.sent and judge.calls > 0 and own.sent == []
        assert SECRET not in response.text

    def test_the_judge_is_the_theses_unless_the_reader_names_another(self, server: Any) -> None:
        client, _, _, built = server
        _solve(client, {"X-Provider-Key": SECRET}, generator="openrouter")
        ((writes, _, _),) = built["writers"]
        ((judges, _, _),) = built["judges"]
        assert writes == _openrouter().suggested[0]
        assert judges == "nvidia/nemotron-3-super-120b-a12b"

    def test_the_solvers_own_writer_and_judge_are_back_after_the_question(
        self, server: Any
    ) -> None:
        client, solver, own, _ = server
        judge = solver.observed[1].inner
        _solve(client, {"X-Provider-Key": SECRET}, generator="openrouter")
        assert solver.observed[0].inner is own and solver.observed[1].inner is judge

    def test_nvidia_too_needs_no_access_key_and_asks_nvidia(self, server: Any) -> None:
        client, _, _, built = server
        response = _solve(client, {"X-Provider-Key": SECRET}, generator="nvidia")
        assert response.status_code == 200
        assert built["providers"] == ["nvidia", "nvidia"]
        ((writes, _, _),) = built["writers"]
        assert writes == _nvidia().suggested[0]

    def test_openrouter_without_a_key_is_refused_before_any_call(self, server: Any) -> None:
        client, _, own, built = server
        assert _solve(client, generator="openrouter").status_code == 422
        assert built["writers"] == [] and own.sent == []

    def test_the_servers_own_model_is_not_there_to_ask(self, server: Any) -> None:
        client, *_ = server
        assert _solve(client, {"X-Access-Key": ACCESS}).status_code == 409

    def test_the_clusters_models_need_the_cluster(self, server: Any) -> None:
        client, *_ = server
        assert _solve(client, {"X-Access-Key": ACCESS}, generator="qwen3").status_code == 409

    def test_the_credit_is_read_with_the_readers_key(self, server: Any) -> None:
        client, *_ = server
        response = client.post(
            "/api/providers/openrouter/credit", headers={"X-Provider-Key": SECRET}
        )
        assert response.status_code == 200
        assert response.json() == {
            "limit": None,
            "limit_remaining": None,
            "usage": 0.5,
            "usage_daily": 0.1,
            "balance": 3.75,
        }
        assert client.post("/api/providers/openrouter/credit").status_code == 422
        # NVIDIA counts requests, not money: there is no credit to read.
        nvidia = client.post("/api/providers/nvidia/credit", headers={"X-Provider-Key": SECRET})
        assert nvidia.status_code == 404
        assert client.post("/api/providers/nowhere/credit").status_code == 404

    def test_the_models_are_listed_with_their_prices(self, server: Any) -> None:
        client, *_ = server
        assert client.get("/api/providers/openrouter/models").json() == [
            {"id": "x/y", "name": "Y", "prompt": 0.0, "completion": 0.0}
        ]
        assert client.get("/api/providers/nvidia/models").json() == [
            {"id": "n/m", "name": "n/m", "prompt": None, "completion": None}
        ]


def test_without_the_switch_nothing_of_this_exists(tmp_path: Path) -> None:
    library = api.Library(root=REPO, results=tmp_path, environ={})
    client = TestClient(api.create_app(library, builder=lambda: "never"))
    status = client.get("/api/status").json()
    assert status["mode"] == "replay" and status["own_models"] is None
    assert client.post("/api/providers/openrouter/credit").status_code in (404, 405)
    assert client.get("/api/live").json()["state"] == "idle"  # nothing built at start
