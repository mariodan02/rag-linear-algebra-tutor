"""The HTTP face: what it sends, and the rules it cannot break while sending it.

The runs are the synthetic ones of `test_runs.py`; the catalogue is the course's
own, skipped where its texts (derived, gitignored) are absent. Every rule tested
here is one the page relies on: replay unless live is asked for by name, the
CAS and the judge sent apart and never merged, reportability sent as the run
recorded it, and no route that could call a model or write a file.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from linalg_solver.api import MODE_ENV, Library, create_app
from test_runs import _gal, _rq2

REPO = Path(__file__).resolve().parents[2]
PROBLEMS = REPO / "eval_sets/gal/problems"
KEY_ENV = "LINALG_RAG_VLLM_KEY"


def _client(root: Path, results: Path, environ: dict[str, str] | None = None) -> TestClient:
    library = Library(
        root=root,
        results=results,
        config=REPO / "webapp/config/solver.yaml",
        arm=REPO / "experiments/rq2_agentic/config.yaml",
        environ=environ or {},
    )
    return TestClient(create_app(library))


@pytest.fixture
def runs(tmp_path: Path) -> Path:
    results = tmp_path / "results"
    _gal(results, limit=None)
    _rq2(results, probe=True)
    return results


class TestReplayUnlessLiveIsAskedForByName:
    def test_the_default_is_replay_even_with_a_key(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(KEY_ENV, "k")
        status = _client(REPO, tmp_path).get("/api/status").json()
        assert status["mode"] == "replay"
        assert MODE_ENV in status["replay_reason"]

    def test_live_without_the_key_stays_replay_and_says_why(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv(KEY_ENV, raising=False)
        status = _client(REPO, tmp_path, {MODE_ENV: "live"}).get("/api/status").json()
        assert status["mode"] == "replay"
        assert KEY_ENV in status["replay_reason"]
        assert status["model"]["key_present"] is False

    def test_live_needs_both(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(KEY_ENV, "k")
        status = _client(REPO, tmp_path, {MODE_ENV: "live"}).get("/api/status").json()
        assert (status["mode"], status["replay_reason"]) == ("live", None)

    def test_the_key_itself_is_never_sent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(KEY_ENV, "a-secret-value")
        client = _client(REPO, tmp_path, {MODE_ENV: "live"})
        assert "a-secret-value" not in client.get("/api/status").text

    def test_the_caps_are_the_configs(self, tmp_path: Path) -> None:
        status = _client(REPO, tmp_path).get("/api/status").json()
        assert (status["max_regenerations"], status["max_searches"]) == (3, 3)


class TestRecordedRuns:
    def test_each_run_is_named_and_says_whether_it_may_be_reported(
        self, tmp_path: Path, runs: Path
    ) -> None:
        results = tmp_path / "limited"
        _gal(results, limit=10, run_id="run0")
        listed = {
            r["run_id"]: r
            for r in _client(tmp_path, runs).get("/api/runs", params={"all": True}).json()
        }
        gal = listed["run1"]
        assert (gal["reportable"], gal["probe"], gal["item_limit"]) == (True, False, None)
        assert (gal["commit"], gal["dirty"], gal["items"]) == ("0123456789ab", False, 1)
        limited = _client(tmp_path, results).get("/api/runs", params={"all": True}).json()
        assert [(r["reportable"], r["item_limit"]) for r in limited] == [(False, 10)]

    def test_keys_are_directories_so_they_cannot_collide(self, tmp_path: Path, runs: Path) -> None:
        keys = [
            r["key"] for r in _client(tmp_path, runs).get("/api/runs", params={"all": True}).json()
        ]
        assert keys == ["rq3_gal_final~run1"]  # the probe beside it is never listed

    def test_no_results_directory_is_an_empty_list(self, tmp_path: Path) -> None:
        assert _client(tmp_path, tmp_path / "absent").get("/api/runs").json() == []


class TestOneItemBothInstrumentsApart:
    def _item(self, tmp_path: Path, runs: Path, key: str) -> dict[str, Any]:
        response = _client(tmp_path, runs).get(f"/api/runs/{key}/items/gal-1")
        assert response.status_code == 200
        body: dict[str, Any] = response.json()
        return body

    def test_every_step_carries_both_readings_and_the_worst_outcome(
        self, tmp_path: Path, runs: Path
    ) -> None:
        body = self._item(tmp_path, runs, "rq3_gal_final~run1")
        (attempt,) = body["record"]["attempts"]
        steps = attempt["steps"]
        # verified + abstained is abstained (D3), a step with no claim has no outcome.
        assert [s["outcome"] for s in steps] == ["abstained", None, "refuted"]
        assert [s["judge_is_sound"] for s in steps] == [True, None, False]
        assert attempt["sympy"]["steps_with_claims"] == 2
        assert attempt["sympy"]["n_steps"] == 3
        assert (attempt["judge"]["sound"], attempt["judge"]["unsound"]) == (1, 1)

    def test_a_refutation_the_model_never_saw_is_marked(self, tmp_path: Path, runs: Path) -> None:
        body = self._item(tmp_path, runs, "rq2_agentic~rq2_agentic_verify_regenerate~run2")
        first, last = body["record"]["attempts"]
        assert first["steps"][0]["claims"][0]["detail_withheld_from_model"] is True
        assert last["returned"] and last["rewritten_from"] == 1

    def test_no_single_number_merges_the_two_instruments(self, tmp_path: Path, runs: Path) -> None:
        text = json.dumps(self._item(tmp_path, runs, "rq3_gal_final~run1"))
        assert not re.search(r'"[a-z_]*(score|accuracy|mastery|percent|grade)[a-z_]*"', text)

    def test_an_item_outside_the_catalogue_carries_no_exercise(
        self, tmp_path: Path, runs: Path
    ) -> None:
        assert self._item(tmp_path, runs, "rq3_gal_final~run1")["exercise"] is None

    @pytest.mark.parametrize(
        "path",
        ["/api/runs/nope/items", "/api/runs/rq3_gal_final~run1/items/nope", "/api/exercises/nope"],
    )
    def test_what_is_not_there_is_a_404(self, tmp_path: Path, runs: Path, path: str) -> None:
        assert _client(tmp_path, runs).get(path).status_code == 404


def test_in_replay_no_route_can_call_a_model(tmp_path: Path) -> None:
    """Replay is read-only: the only POSTs are the live ones, and they refuse."""
    built: list[int] = []
    app = create_app(
        Library(root=REPO, results=tmp_path, environ={}),
        builder=lambda: built.append(1) or "never",
    )
    posts = {route.path for route in app.routes if "POST" in getattr(route, "methods", set())}
    assert posts == {
        "/api/live/warm",
        "/api/live/solve",
        "/api/live/check",
        "/api/live/practice",
        "/api/live/cancel",
    }
    client = TestClient(app)
    for path in sorted(posts):
        body = {"problem": "Rango di A?", "solution": "rank(A) = 1", "step": "s", "job": "x"}
        response = client.post(path, json=body)
        assert response.status_code == 409
        assert "replay" in response.json()["detail"]
    assert built == []


@pytest.mark.skipif(not PROBLEMS.is_dir(), reason="problem texts are derived (DECISIONS.md §6)")
class TestTheCoursesExercises:
    def test_topics_count_every_exercise(self, tmp_path: Path) -> None:
        client = _client(REPO, tmp_path)
        exercises = client.get("/api/exercises").json()
        assert sum(t["exercises"] for t in client.get("/api/topics").json()) == len(exercises)

    def test_an_exercise_carries_its_curated_stratum_its_maths_and_the_books_hints(
        self, tmp_path: Path
    ) -> None:
        client = _client(REPO, tmp_path)
        first = client.get("/api/exercises").json()[0]
        detail = client.get(f"/api/exercises/{first['item_id']}").json()
        assert detail["stratum"] in {"fully_verifiable", "partially_verifiable", "not_verifiable"}
        assert "$" in detail["statement_md"]
        assert all(h["name"] for h in detail["hints"])

    def test_filters_narrow_and_never_widen(self, tmp_path: Path) -> None:
        client = _client(REPO, tmp_path)
        every = client.get("/api/exercises").json()
        fully = client.get("/api/exercises", params={"stratum": "fully_verifiable"}).json()
        assert 0 < len(fully) < len(every)
        assert {e["stratum"] for e in fully} == {"fully_verifiable"}


class TestSolveReplaysTheArmTheAppRuns:
    def test_it_replays_a_reportable_run_of_that_arm(self, tmp_path: Path) -> None:
        results = tmp_path / "results"
        _rq2(results, probe=False)
        client = _client(tmp_path, results)
        key = client.get("/api/status").json()["replay_run"]
        assert key == "rq2_agentic~rq2_agentic_verify_regenerate~run2"
        body = client.get("/api/replay/gal-1").json()
        assert body["run"]["key"] == key
        assert len(body["record"]["attempts"]) == 2

    def test_a_probe_is_never_replayed(self, tmp_path: Path) -> None:
        results = tmp_path / "results"
        _rq2(results, probe=True)
        client = _client(tmp_path, results)
        assert client.get("/api/status").json()["replay_run"] is None
        assert client.get("/api/replay/gal-1").status_code == 404

    def test_a_run_of_another_experiment_is_not_the_arm(self, tmp_path: Path, runs: Path) -> None:
        """A full RQ3 run is reportable, and still not what the app runs."""
        client = _client(tmp_path, runs)
        assert client.get("/api/status").json()["replay_run"] is None


class TestOnlyTheRunThatCounts:
    """By default one run per model and experiment: the newest reportable one."""

    def _snapshot(self, run: Path, model: str) -> None:
        manifest = json.loads((run / "run_manifest.json").read_text())
        manifest["config_snapshot"] = {"llm_backend": {"params": {"model_id": model}}}
        (run / "run_manifest.json").write_text(json.dumps(manifest))

    def test_the_model_is_read_from_the_runs_own_config(self, tmp_path: Path) -> None:
        results = tmp_path / "results"
        self._snapshot(_gal(results, limit=None), "meta-llama/Llama-3.3-70B-Instruct")
        (run,) = _client(tmp_path, results).get("/api/runs").json()
        assert run["model"] == "meta-llama/Llama-3.3-70B-Instruct"

    def test_a_later_run_of_the_same_model_and_experiment_replaces_the_earlier(
        self, tmp_path: Path
    ) -> None:
        results = tmp_path / "results"
        _gal(results, limit=None, run_id="run1")
        _gal(results, limit=None, run_id="run2")  # created a day later, by `_manifest`
        default = _client(tmp_path, results).get("/api/runs").json()
        assert [r["run_id"] for r in default] == ["run2"]
        every = _client(tmp_path, results).get("/api/runs", params={"all": True}).json()
        assert {r["run_id"] for r in every} == {"run1", "run2"}

    def test_another_model_is_another_entry(self, tmp_path: Path) -> None:
        results = tmp_path / "results"
        self._snapshot(_gal(results, limit=None, run_id="run1"), "nvidia/nemotron")
        self._snapshot(_gal(results, limit=None, run_id="run2"), "meta-llama/llama")
        assert len(_client(tmp_path, results).get("/api/runs").json()) == 2

    def test_a_probe_is_never_listed_not_even_when_asked(self, tmp_path: Path, runs: Path) -> None:
        for params in ({}, {"all": True}):
            listed = _client(tmp_path, runs).get("/api/runs", params=params).json()
            assert not any(r["probe"] for r in listed)

    def test_limited_runs_show_only_when_asked(self, tmp_path: Path) -> None:
        results = tmp_path / "results"
        _gal(results, limit=10)
        assert _client(tmp_path, results).get("/api/runs").json() == []
        every = _client(tmp_path, results).get("/api/runs", params={"all": True}).json()
        assert [r["item_limit"] for r in every] == [10]


class TestTheKeyOnASharedCluster:
    """With `LINALG_SOLVER_API_KEY` set, no `/api` answer leaves without it."""

    def test_without_the_key_nothing_answers(self, tmp_path: Path) -> None:
        from linalg_solver.api import API_KEY_ENV

        client = _client(REPO, tmp_path, {API_KEY_ENV: "s3cret"})
        assert client.get("/api/status").status_code == 401
        assert client.post("/api/live/solve", json={"problem": "x"}).status_code == 401
        wrong = {"Authorization": "Bearer nope"}
        assert client.get("/api/status", headers=wrong).status_code == 401

    def test_with_the_key_it_answers(self, tmp_path: Path) -> None:
        from linalg_solver.api import API_KEY_ENV

        client = _client(REPO, tmp_path, {API_KEY_ENV: "s3cret"})
        ok = {"Authorization": "Bearer s3cret"}
        assert client.get("/api/status", headers=ok).status_code == 200

    def test_without_a_key_configured_it_is_open(self, tmp_path: Path) -> None:
        assert _client(REPO, tmp_path).get("/api/status").status_code == 200


class TestWhoseSolution:
    """The solver offers the app's own arm first, then each model's RQ5 run."""

    def _rq5(self, results: Path, model: str, run_id: str = "run5") -> None:
        import shutil

        source = _gal(results / "tmp", limit=None, run_id=run_id)
        target = results / "rq5_small_open_no_retrieval" / run_id
        shutil.copytree(source, target)
        shutil.rmtree(results / "tmp")
        manifest = json.loads((target / "run_manifest.json").read_text())
        manifest["experiment_id"] = "rq5_small_open_no_retrieval"
        manifest["config_snapshot"] = {"llm_backend": {"params": {"model_id": model}}}
        (target / "run_manifest.json").write_text(json.dumps(manifest))

    def test_the_apps_arm_first_then_rq5_and_nothing_else(self, tmp_path: Path) -> None:
        results = tmp_path / "results"
        _rq2(results, probe=False)
        _gal(results, limit=None)  # RQ3: a different question, not offered
        self._rq5(results, "meta-llama/Llama-3.3-70B-Instruct")
        listed = _client(tmp_path, results).get("/api/solutions").json()
        assert [(s["app"], s["experiment_id"]) for s in listed] == [
            (True, "rq2_agentic_verify_regenerate"),
            (False, "rq5_small_open_no_retrieval"),
        ]
        assert listed[1]["model"] == "meta-llama/Llama-3.3-70B-Instruct"

    def test_each_source_opens_the_same_exercise(self, tmp_path: Path) -> None:
        results = tmp_path / "results"
        _rq2(results, probe=False)
        self._rq5(results, "meta-llama/Llama-3.3-70B-Instruct")
        client = _client(tmp_path, results)
        for source in client.get("/api/solutions").json():
            body = client.get(f"/api/runs/{source['key']}/items/gal-1").json()
            assert body["record"]["item_id"] == "gal-1"

    def test_a_probe_of_the_apps_arm_is_not_offered(self, tmp_path: Path) -> None:
        results = tmp_path / "results"
        _rq2(results, probe=True)
        assert _client(tmp_path, results).get("/api/solutions").json() == []


def test_a_run_removed_while_the_server_runs_just_disappears(tmp_path: Path) -> None:
    """Cleaning results/ with the server up used to turn /api/runs into a 500."""
    import shutil

    results = tmp_path / "results"
    _gal(results, limit=None, run_id="run1")
    _gal(results / "other", limit=None, run_id="run2")
    client = _client(tmp_path, results)
    assert len(client.get("/api/runs", params={"all": True}).json()) == 2
    shutil.rmtree(results / "other")
    response = client.get("/api/runs", params={"all": True})
    assert response.status_code == 200
    assert [r["run_id"] for r in response.json()] == ["run1"]
