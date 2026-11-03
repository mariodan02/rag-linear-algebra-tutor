"""The commercial generator, paid with the reader's key, for one question.

No test here reaches OpenRouter: the transport is a stand-in, and the live
path uses a scripted "commercial" model. What is tested is the promise the page
makes to whoever types a key: it is used for that question and nothing else,
never kept, never returned; the judge stays Nemotron; and the solver's own model
is back for the next question.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")

from linalg_solver.providers import SessionKeyBackend, commercial_backend, commercial_params
from test_live import _events, _solver
from test_solver import A, _claim, _Reciting, _steps

REPO = Path(__file__).resolve().parents[2]
SECRET = "sk-or-reader-secret"


class TestTheBackend:
    def test_the_key_goes_in_the_call_and_nowhere_else(self) -> None:
        seen: list[Mapping[str, str]] = []

        def transport(url: str, headers: Mapping[str, str], body: bytes, timeout: float) -> Any:
            seen.append(dict(headers))
            return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}

        backend = commercial_backend(REPO, SECRET, transport=transport)
        from linalg_rag.protocols import ChatMessage, GenerationParams, MessageRole

        backend.generate([ChatMessage(role=MessageRole.USER, content="x")], GenerationParams())
        assert seen[0]["Authorization"] == f"Bearer {SECRET}"
        assert SECRET not in json.dumps(backend._params)

    def test_it_is_rq5s_endpoint(self) -> None:
        params = commercial_params(REPO)
        assert params is not None
        backend = commercial_backend(REPO, SECRET)
        assert backend.model_id == params["model_id"] == "openai/gpt-5.2-20251211"
        assert backend.request_fields == params["request_fields"]
        assert backend.base_url == "https://openrouter.ai/api/v1"

    def test_an_empty_key_is_refused_at_the_call(self) -> None:
        from linalg_rag.models.chat_backend import BackendError

        with pytest.raises(BackendError):
            SessionKeyBackend(key="", base_url="https://x.example/v1", model_id="m")._headers()


@pytest.fixture
def paid(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    """A live API whose "commercial" model is scripted and records who called it."""
    from fastapi.testclient import TestClient

    from linalg_solver.api import MODE_ENV, Library, create_app

    monkeypatch.setenv("LINALG_RAG_VLLM_KEY", "k")
    replies = [
        '{"methods": ["Determinant"]}',  # the plan (`methods.py`): one method, the ordinary solve
        _steps("Calcoliamo det(A) = -2.", "Il rango di A e' 2."),
        _claim("determinant_value", A, scalar="-2"),
        _claim("rank", A, integer=2),
    ]
    solver, own = _solver(list(replies) * 2)
    commercial = _Reciting(list(replies))
    commercial.model_id = "fake-commercial"
    keys: list[str] = []

    def paying(key: str) -> Any:
        keys.append(key)
        return commercial

    library = Library(root=REPO, results=tmp_path, environ={MODE_ENV: "live"})
    client = TestClient(create_app(library, builder=lambda: solver, commercial=paying))
    client.post("/api/live/warm")
    import time

    for _ in range(100):
        if client.get("/api/live").json()["state"] == "ready":
            break
        time.sleep(0.05)
    return client, own, commercial, keys, solver


BODY = {"problem": "Sia A = [[1,2],[3,4]]. Rango?", "generator": "commercial"}


def test_no_key_no_commercial_question(paid: Any) -> None:
    client, own, commercial, keys, _ = paid
    assert client.post("/api/live/solve", json=BODY).status_code == 422
    assert keys == [] and commercial.sent == [] and own.sent == []


def test_the_commercial_model_writes_and_nemotron_still_judges(paid: Any) -> None:
    client, own, commercial, keys, solver = paid
    response = client.post("/api/live/solve", json=BODY, headers={"X-Provider-Key": SECRET})
    assert response.status_code == 200
    assert keys == [SECRET]
    assert commercial.sent and own.sent == []  # the writer was the commercial one
    judge = solver.observed[1].inner
    assert judge.calls > 0  # the judge kept its own model
    assert SECRET not in response.text
    name, result = _events(response.text)[-1]
    assert name == "result" and result["record"]["attempts"]


def test_the_solvers_own_model_is_back_for_the_next_question(paid: Any) -> None:
    client, own, commercial, _, solver = paid
    client.post("/api/live/solve", json=BODY, headers={"X-Provider-Key": SECRET})
    assert solver.observed[0].inner is own
    assert solver.observed[0].model_id == own.model_id
    sent_before = len(commercial.sent)
    client.post("/api/live/solve", json={"problem": BODY["problem"]})
    assert len(commercial.sent) == sent_before and own.sent
