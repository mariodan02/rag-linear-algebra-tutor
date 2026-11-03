"""The other open models, offered while their job on the cluster runs.

No cluster here: a job's state is two files in a temporary directory, and the
model behind them is scripted. The table of models is read against the job
script itself, so the solver can never offer a model the job does not serve.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")

from linalg_solver.cluster_models import CLUSTER_MODELS, GENERATORS_ENV, backend, offered
from test_live import _solver
from test_solver import A, _claim, _Reciting, _steps

REPO = Path(__file__).resolve().parents[2]
JOB = REPO / "webapp/hpc/serve_generator.sbatch"


def _running(directory: Path, name: str) -> None:
    (directory / name).mkdir(parents=True)
    (directory / name / "node").write_text("gnode42:8001\n")
    (directory / name / "key").write_text("the-generator-key\n")


def test_the_solver_offers_exactly_what_the_job_serves() -> None:
    text = JOB.read_text(encoding="utf-8")
    served = {
        name: (repo, rev)
        for name, repo, rev in re.findall(
            r"^\s*(\w+)\) REPO_ID=(\S+)\s*\n\s*REV=(\w+)", text, flags=re.MULTILINE
        )
    }
    assert served == {n: (m.model_id, m.model_version) for n, m in CLUSTER_MODELS.items()}


def test_a_model_is_offered_only_while_its_files_are_there(tmp_path: Path) -> None:
    assert offered(None) == {"qwen3": False, "llama": False}
    _running(tmp_path, "qwen3")
    assert offered(tmp_path) == {"qwen3": True, "llama": False}


def test_the_backend_reaches_the_node_with_its_key(tmp_path: Path) -> None:
    _running(tmp_path, "llama")
    found = backend(tmp_path, "llama")
    assert found is not None
    assert found.base_url == "http://gnode42:8001/v1"
    assert found.model_id == "meta-llama/Llama-3.3-70B-Instruct"
    assert found._headers()["Authorization"] == "Bearer the-generator-key"
    assert "the-generator-key" not in str(found._params)
    assert backend(tmp_path, "qwen3") is None


@pytest.fixture
def cluster(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    from fastapi.testclient import TestClient

    import linalg_solver.api as api
    from linalg_solver.api import MODE_ENV, Library, create_app

    monkeypatch.setenv("LINALG_RAG_VLLM_KEY", "k")
    generators = tmp_path / "generators"
    _running(generators, "qwen3")
    replies = [
        '{"methods": ["Determinant"]}',  # the plan (`methods.py`): one method, the ordinary solve
        _steps("Calcoliamo det(A) = -2.", "Il rango di A e' 2."),
        _claim("determinant_value", A, scalar="-2"),
        _claim("rank", A, integer=2),
    ]
    solver, own = _solver(list(replies))
    qwen = _Reciting(list(replies))
    qwen.model_id = "Qwen/Qwen3-235B-A22B-Instruct-2507-FP8"
    monkeypatch.setattr(api, "cluster_backend", lambda directory, name: qwen)
    library = Library(
        root=REPO,
        results=tmp_path,
        environ={MODE_ENV: "live", GENERATORS_ENV: str(generators)},
    )
    client = TestClient(create_app(library, builder=lambda: solver))
    client.post("/api/live/warm")
    for _ in range(100):
        if client.get("/api/live").json()["state"] == "ready":
            break
        time.sleep(0.05)
    return client, own, qwen, solver


def test_the_page_is_told_which_models_are_running(cluster: Any) -> None:
    client, *_ = cluster
    assert client.get("/api/status").json()["cluster_models"] == {"qwen3": True, "llama": False}


def test_a_model_that_is_not_running_is_refused(
    cluster: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import linalg_solver.api as api

    client, *_ = cluster
    monkeypatch.setattr(api, "cluster_backend", lambda directory, name: None)
    response = client.post("/api/live/solve", json={"problem": "Rango?", "generator": "llama"})
    assert response.status_code == 409 and "llama" in response.json()["detail"]


def test_qwen_writes_and_nemotron_judges(cluster: Any) -> None:
    client, own, qwen, solver = cluster
    body = {"problem": "Sia A = [[1,2],[3,4]]. Rango?", "generator": "qwen3"}
    assert client.post("/api/live/solve", json=body).status_code == 200
    assert qwen.sent and own.sent == []
    assert solver.observed[1].inner.calls > 0
    assert solver.observed[0].inner is own  # back to Nemotron for the next question
