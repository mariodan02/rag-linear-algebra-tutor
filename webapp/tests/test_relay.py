"""A public server with no model, forwarding live questions to the node's API.

Two real servers: the "node" --- the API as the GPU job runs it, key-protected,
with the scripted solver of `test_live` --- on a free port in a thread, and the
"VPS" in front of it, configured only with the node's address and the file
holding its key. What is tested is what a reader of the public page meets: live
while the window is open, replay when it is not, a professor's key checked
before anything leaves the server, and the node's stream passed through whole.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

import uvicorn
from fastapi.testclient import TestClient

from linalg_solver.access import ACCESS_ENV, ACCESS_HEADER, digest
from linalg_solver.api import API_KEY_ENV, MAX_PROBLEM, MODE_ENV, Library, create_app
from linalg_solver.relay import UPSTREAM_ENV, UPSTREAM_KEY_ENV
from test_live import _events, _solver
from test_solver import A, _claim, _steps

REPO = Path(__file__).resolve().parents[2]
NODE_KEY = "the-node-key"
PROFESSOR = {ACCESS_HEADER: "professore"}


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
        return port


PLAN_ONE = '{"methods": ["Determinant"]}'


@pytest.fixture
def node(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[str]:
    """The node's API, as the GPU job runs it: live, behind its own key."""
    monkeypatch.setenv("LINALG_RAG_VLLM_KEY", "k")
    solver, _ = _solver(
        [
            PLAN_ONE,  # the app plans the methods first (`methods.py`); one, the ordinary solve
            _steps("Calcoliamo det(A) = -2.", "Il rango di A e' 2."),
            _claim("determinant_value", A, scalar="-2"),
            _claim("rank", A, integer=2),
        ]
    )
    library = Library(
        root=REPO, results=tmp_path, environ={MODE_ENV: "live", API_KEY_ENV: NODE_KEY}
    )
    port = _free_port()
    server = uvicorn.Server(
        uvicorn.Config(
            create_app(library, builder=lambda: solver),
            host="127.0.0.1",
            port=port,
            log_level="warning",
        )
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(200):
        if server.started:
            break
        time.sleep(0.02)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=5)


def _vps(tmp_path: Path, upstream: str, key: str = NODE_KEY) -> TestClient:
    key_file = tmp_path / "node_key"
    key_file.write_text(key + "\n")
    library = Library(
        root=REPO,
        results=tmp_path,
        environ={
            UPSTREAM_ENV: upstream,
            UPSTREAM_KEY_ENV: str(key_file),
            ACCESS_ENV: digest("professore"),
        },
    )
    return TestClient(create_app(library))


def _ready(vps: TestClient) -> None:
    assert vps.post("/api/live/warm", headers=PROFESSOR).status_code == 200
    for _ in range(200):
        if vps.get("/api/live").json()["state"] == "ready":
            return
        time.sleep(0.05)
    raise AssertionError("the node's solver never became ready")


def test_live_while_the_window_is_open(node: str, tmp_path: Path) -> None:
    status = _vps(tmp_path, node).get("/api/status").json()
    assert (status["mode"], status["access_required"]) == ("live", True)


def test_replay_when_nothing_answers(tmp_path: Path) -> None:
    status = _vps(tmp_path, f"http://127.0.0.1:{_free_port()}").get("/api/status").json()
    assert status["mode"] == "replay" and "no live window" in status["replay_reason"]


def test_replay_when_the_nodes_key_is_wrong(node: str, tmp_path: Path) -> None:
    assert _vps(tmp_path, node, key="stale").get("/api/status").json()["mode"] == "replay"


def test_nothing_leaves_the_server_without_a_professors_key(node: str, tmp_path: Path) -> None:
    vps = _vps(tmp_path, node)
    assert vps.post("/api/live/warm").status_code == 403
    assert vps.post("/api/live/solve", json={"problem": "Rango?"}).status_code == 403
    assert vps.get("/api/live").json()["state"] == "idle"  # the node was never asked to build


def test_a_question_goes_through_and_the_stream_comes_back_whole(node: str, tmp_path: Path) -> None:
    vps = _vps(tmp_path, node)
    _ready(vps)
    response = vps.post(
        "/api/live/solve", json={"problem": "Sia A = [[1,2],[3,4]]. Rango?"}, headers=PROFESSOR
    )
    assert response.status_code == 200
    events = _events(response.text)
    assert any(name == "call" for name, _ in events)
    name, result = events[-1]
    assert name == "result"
    (attempt,) = result["record"]["attempts"]
    assert [s["outcome"] for s in attempt["steps"]] == ["verified", "verified"]


def test_the_nodes_refusals_arrive_as_refusals(node: str, tmp_path: Path) -> None:
    vps = _vps(tmp_path, node)
    _ready(vps)
    empty: dict[str, Any] = {"problem": "Rango?", "solution": "   "}
    response = vps.post("/api/live/check", json=empty, headers=PROFESSOR)
    assert response.status_code == 422
    assert "step" in json.dumps(response.json())


def test_too_long_a_question_never_leaves_the_server(tmp_path: Path) -> None:
    vps = _vps(tmp_path, f"http://127.0.0.1:{_free_port()}")  # nothing answers there
    long = {"problem": "x" * (MAX_PROBLEM + 1)}
    assert vps.post("/api/live/solve", json=long, headers=PROFESSOR).status_code == 422


def test_a_stop_is_forwarded_to_the_node(node: str, tmp_path: Path) -> None:
    vps = _vps(tmp_path, node)
    assert vps.post("/api/live/cancel", json={"job": "x"}).status_code == 403
    response = vps.post("/api/live/cancel", json={"job": "x"}, headers=PROFESSOR)
    assert (response.status_code, response.json()) == (200, {"cancelled": False})
