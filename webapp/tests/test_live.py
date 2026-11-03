"""The solver against a model: built once, one job at a time, every call reported.

The model is scripted (`test_solver._Reciting`), the rest is real: the loop, the
generator's parsing, the CAS in its worker process, the judge's rubric. What is
tested is the live path's own promise --- the page sees each model call as it
happens, then a record in the shape a recorded run has, and a course exercise
reaches the model as the book's source.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

import linalg_solver.build as build
from linalg_rag.agent.loop import VerifyRegenerateLoop, load_loop_notes
from linalg_rag.verification.sympy_tool import SympyVerifier
from linalg_solver.api import (
    MAX_PRACTICE_STEPS,
    MAX_PROBLEM,
    MAX_SOLUTION,
    MAX_STEP,
    MODE_ENV,
    Library,
    create_app,
)
from linalg_solver.cas_process import ProcessVerifier
from linalg_solver.live import Busy, LiveSolver, NotReady
from linalg_solver.methods import METHODS_PROMPT, solve_methods
from linalg_solver.progress import ObservedBackend
from test_solver import REPO, A, _claim, _generator, _judge, _Judging, _Reciting, _steps

KEY_ENV = "LINALG_RAG_VLLM_KEY"
#: The app plans the methods before solving (`methods.py`): one method is the ordinary solve.
PLAN_ONE = '{"methods": ["Determinant"]}'
DECLINE = '{"formalisable": false}'


def _solver(replies: list[str], backend: _Reciting | None = None) -> tuple[build.Solver, _Reciting]:
    settings = build.read_settings(REPO / "webapp/config/solver.yaml", root=REPO)
    assert not isinstance(settings, str)
    backend = backend or _Reciting(replies)
    observed = ObservedBackend(backend, signatures={})
    generator = _generator(observed)
    verifier = ProcessVerifier(SympyVerifier(tolerance=None, seconds=10.0, max_entries=1024))
    notes, digest = load_loop_notes(REPO / "prompts/agent/loop_notes.yaml", allow_draft=True)
    judging = ObservedBackend(_Judging(), signatures={})
    solver = build.Solver(
        settings=settings,
        loop=VerifyRegenerateLoop(
            generator=generator,
            verifier=verifier,
            notes=notes,
            notes_sha256=digest,
            max_regenerations=3,
        ),
        generator=generator,
        verifier=verifier,
        judge=_judge(judging),
        measurer=None,
        chunk_text={},
        n_chunks=0,
        observed=(observed, judging),
    )
    return solver, backend


def _events(text: str) -> list[tuple[str, dict[str, Any]]]:
    out = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


@pytest.fixture
def live(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    monkeypatch.setenv(KEY_ENV, "k")

    def make(replies: list[str]) -> tuple[TestClient, _Reciting]:
        solver, backend = _solver(replies)
        library = Library(root=REPO, results=tmp_path, environ={MODE_ENV: "live"})
        client = TestClient(create_app(library, builder=lambda: solver))
        client.post("/api/live/warm")
        for _ in range(100):
            if client.get("/api/live").json()["state"] == "ready":
                break
            time.sleep(0.05)
        return client, backend

    return make


def test_solve_streams_every_call_then_a_record_with_both_readings(live: Any) -> None:
    client, _ = live(
        [
            PLAN_ONE,
            _steps("Calcoliamo det(A) = -2.", "Il rango di A e' 1."),
            _claim("determinant_value", A, scalar="-2"),
            _claim("rank", A, integer=1),
            _steps("Il rango di A e' 2."),
            _claim("rank", A, integer=2),
        ]
    )
    response = client.post("/api/live/solve", json={"problem": "Sia A = [[1,2],[3,4]]. Rango?"})
    assert response.status_code == 200
    events = _events(response.text)
    calls = [data for name, data in events if name == "call"]
    assert calls and any(c["seconds"] is not None for c in calls)
    name, result = events[-1]
    assert name == "result"
    first, last = result["record"]["attempts"]
    assert first["steps"][1]["outcome"] == "refuted"
    assert first["steps"][1]["claims"][0]["detail_withheld_from_model"] is True
    assert last["rewritten_from"] == 2 and last["returned"]
    assert all(step["judged"] for step in last["steps"])
    # No search ran in this loop, so the record carries the field and no excerpt.
    assert first["excerpts"] == [] and last["excerpts"] == []
    assert result["exercise"] is None and result["problem"].startswith("Sia A")


def test_check_never_rewrites_the_students_steps(live: Any) -> None:
    client, _ = live([_claim("determinant_value", A, scalar="-2"), DECLINE])
    response = client.post(
        "/api/live/check",
        json={
            "problem": "Rango di A = [[1,2],[3,4]]?",
            "solution": "det(A) = -2\nQuindi A e' invertibile.",
        },
    )
    (attempt,) = _events(response.text)[-1][1]["record"]["attempts"]
    assert [s["statement"] for s in attempt["steps"]] == ["det(A) = -2", "Quindi A e' invertibile."]
    assert [s["outcome"] for s in attempt["steps"]] == ["verified", None]
    assert attempt["excerpts"] == []


@pytest.mark.skipif(
    not (REPO / "eval_sets/gal/problems").is_dir(), reason="problem texts are derived"
)
def test_a_course_exercise_reaches_the_model_as_the_books_source(live: Any) -> None:
    client, backend = live([PLAN_ONE, _steps("Un passo."), DECLINE])
    item = client.get("/api/exercises").json()[0]["item_id"]
    source = Library(root=REPO, results=REPO).catalogue[item].text
    events = _events(client.post("/api/live/solve", json={"item_id": item}).text)
    assert source.strip()[:60] in backend.sent[0]
    assert events[-1][1]["exercise"]["item_id"] == item


def test_a_failed_first_pass_is_said_not_swallowed(live: Any) -> None:
    client, _ = live([PLAN_ONE, "not json at all"])
    events = _events(client.post("/api/live/solve", json={"problem": "Rango?"}).text)
    assert events[-1][0] == "error"


def test_nothing_to_check_is_refused_before_the_model(live: Any) -> None:
    client, backend = live([])
    assert (
        client.post("/api/live/check", json={"problem": "Rango?", "solution": "  "}).status_code
        == 422
    )
    assert backend.sent == []


def test_not_ready_and_busy_are_said_before_anything_runs() -> None:
    gate = threading.Event()

    class Slow:
        observed = ()

        def listen(self, listener: Any) -> None: ...

    holder = LiveSolver(builder=lambda: "the index could not be built")
    with pytest.raises(NotReady):
        holder.run(lambda solver: {})
    holder.solver = Slow()  # type: ignore[assignment]
    events = holder.run(lambda solver: gate.wait(5) and {})
    with pytest.raises(Busy, match=r"for \d+ s"):  # and for how long, so the reader can judge
        holder.run(lambda solver: {})
    gate.set()
    assert [name for name, _ in events] == ["job", "result"]


def test_a_build_that_fails_says_why() -> None:
    holder = LiveSolver(builder=lambda: "data/raw is missing")
    holder.warm()
    for _ in range(100):
        if holder.state != "building":
            break
        time.sleep(0.02)
    assert (holder.state, holder.reason) == ("failed", "data/raw is missing")


class _Held(_Reciting):
    """Holds the call numbered `at` until released, so a stop can arrive mid-call."""

    def __init__(self, replies: list[str], at: int) -> None:
        super().__init__(replies)
        self.at = at
        self.entered, self.release = threading.Event(), threading.Event()

    def generate(self, messages: Any, params: Any, *, tools: Any = None) -> Any:
        if len(self.sent) + 1 == self.at:
            self.entered.set()
            self.release.wait(5)
        return super().generate(messages, params, tools=tools)


TWO_METHODS = '{"methods": ["Row reduction", "Determinant"]}'


def _two_methods_held() -> tuple[LiveSolver, _Held, Any]:
    """A two-method solve whose first method's writing call is held."""
    backend = _Held([TWO_METHODS, _steps("Riduciamo A."), DECLINE] * 3, at=2)
    solver, _ = _solver([], backend)
    holder = LiveSolver(builder=lambda: solver)
    holder.solver = solver

    def job(t: Any) -> dict[str, Any]:
        return solve_methods(t, "Rango di A?", "", methods=3, prompt_path=REPO / METHODS_PROMPT)

    return holder, backend, job


def _free(holder: LiveSolver) -> bool:
    for _ in range(100):
        try:
            return [n for n, _ in holder.run(lambda t: {})] == ["job", "result"]
        except Busy:
            time.sleep(0.05)
    return False


def test_stop_lets_the_call_under_way_finish_and_starts_no_other() -> None:
    holder, backend, job = _two_methods_held()
    events = holder.run(job)
    name, data = next(events)
    assert name == "job"
    assert backend.entered.wait(5)
    assert not holder.cancel("not-the-id")
    assert holder.cancel(data["id"])
    backend.release.set()
    # Not swallowed by the methods' own `except Exception`: the second method never starts.
    assert [n for n, _ in events][-1] == "cancelled"
    assert len(backend.sent) == 2
    assert _free(holder)


def test_a_reader_who_goes_away_stops_the_job() -> None:
    holder, backend, job = _two_methods_held()
    events = holder.run(job)
    next(events)
    assert backend.entered.wait(5)
    events.close()  # the page closed: the stream is dropped
    backend.release.set()
    assert _free(holder)
    assert len(backend.sent) == 2


def test_too_long_a_question_is_refused_before_the_model(live: Any) -> None:
    client, backend = live([])
    long = {"problem": "x" * (MAX_PROBLEM + 1)}
    response = client.post("/api/live/solve", json=long)
    assert response.status_code == 422 and "limit" in response.json()["detail"]
    solution = {"problem": "Rango?", "solution": "y" * (MAX_SOLUTION + 1)}
    assert client.post("/api/live/check", json=solution).status_code == 422
    assert backend.sent == []


def test_only_the_running_jobs_id_stops_anything(live: Any) -> None:
    client, _ = live([])
    assert client.post("/api/live/cancel", json={"job": "guess"}).json() == {"cancelled": False}


def _practise(client: TestClient, step: str, state: Any = None) -> Any:
    body = {"problem": "Sia A = [[1,2],[3,4]]. Rango?", "step": step, "state": state}
    return client.post("/api/live/practice", json=body)


def test_practice_checks_each_step_once_as_it_is_written(live: Any) -> None:
    client, backend = live([_claim("determinant_value", A, scalar="-2"), DECLINE])
    first = _events(_practise(client, "det(A) = -2").text)[-1]
    assert first[0] == "result"
    (attempt,) = first[1]["record"]["attempts"]
    assert [s["outcome"] for s in attempt["steps"]] == ["verified"]
    second = _events(_practise(client, "Quindi A e' invertibile.", first[1]["state"]).text)[-1][1]
    (attempt,) = second["record"]["attempts"]
    assert [s["statement"] for s in attempt["steps"]] == ["det(A) = -2", "Quindi A e' invertibile."]
    assert [s["outcome"] for s in attempt["steps"]] == ["verified", None]  # carried, not retaken
    assert len(backend.sent) == 2  # one formalisation per step, the first never again
    assert all(step["judged"] for step in attempt["steps"])  # the judge reads the whole solution


def test_practice_refuses_before_the_model(live: Any) -> None:
    client, backend = live([_claim("determinant_value", A, scalar="-2")])
    assert _practise(client, "   ").status_code == 422
    assert _practise(client, "x" * (MAX_STEP + 1)).status_code == 422
    assert _practise(client, "det(A) = -2", {"solution": "forged"}).status_code == 422
    assert backend.sent == []
    state = _events(_practise(client, "det(A) = -2").text)[-1][1]["state"]
    step = state["solution"]["steps"][0]
    full = [dict(step, step_index=i, is_final=False, claims=[]) for i in range(MAX_PRACTICE_STEPS)]
    state["solution"]["steps"] = full
    response = _practise(client, "rank(A) = 2", state)
    assert response.status_code == 422 and str(MAX_PRACTICE_STEPS) in response.json()["detail"]
