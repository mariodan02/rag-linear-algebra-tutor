"""Asking the model wants a personal key; reading the page does not.

The server holds hashes only. Every rule here is what the public page relies
on: no key, no question; a wrong key, no question; the replay open to anyone.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from linalg_solver.access import ACCESS_ENV, ACCESS_HEADER, admits, digest, hashes, new_key
from linalg_solver.api import MODE_ENV, Library, create_app

REPO = Path(__file__).resolve().parents[2]
KEY_ENV = "LINALG_RAG_VLLM_KEY"


class TestTheKeys:
    def test_a_new_key_comes_with_its_own_hash(self) -> None:
        key, hashed = new_key()
        assert digest(key) == hashed and key not in hashed

    def test_hashes_are_read_whatever_the_separator(self) -> None:
        one, two = digest("a"), digest("b")
        assert hashes({ACCESS_ENV: f"{one}, {two}\n"}) == {one, two}
        assert hashes({}) == frozenset()

    def test_something_that_is_not_a_hash_stops_the_start(self) -> None:
        with pytest.raises(ValueError, match="sha256"):
            hashes({ACCESS_ENV: "the-key-itself"})

    def test_nothing_configured_admits_everyone(self) -> None:
        assert admits(frozenset(), None)

    @pytest.mark.parametrize("given", [None, "", "  ", "wrong"])
    def test_a_missing_or_wrong_key_is_refused(self, given: str | None) -> None:
        assert not admits(frozenset({digest("right")}), given)

    def test_the_right_key_is_admitted_among_several(self) -> None:
        assert admits(frozenset({digest("one"), digest("two")}), "two")


@pytest.fixture
def locked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    monkeypatch.setenv(KEY_ENV, "k")
    library = Library(
        root=REPO,
        results=tmp_path,
        environ={MODE_ENV: "live", ACCESS_ENV: digest("professore")},
    )
    return TestClient(create_app(library, builder=lambda: "not built in this test"))


class TestThePublicPage:
    def test_it_says_a_key_is_needed(self, locked: TestClient) -> None:
        assert locked.get("/api/status").json()["access_required"] is True

    @pytest.mark.parametrize("headers", [{}, {ACCESS_HEADER: "indovino"}])
    @pytest.mark.parametrize("path", ["/api/live/warm", "/api/live/solve", "/api/live/check"])
    def test_no_question_without_the_right_key(
        self, locked: TestClient, path: str, headers: dict[str, str]
    ) -> None:
        body = {"problem": "Rango?", "solution": "rank(A) = 1"}
        assert locked.post(path, json=body, headers=headers).status_code == 403

    def test_the_right_key_gets_through(self, locked: TestClient) -> None:
        response = locked.post("/api/live/warm", headers={ACCESS_HEADER: "professore"})
        assert response.status_code == 200

    def test_reading_needs_no_key(self, locked: TestClient) -> None:
        for path in ("/api/status", "/api/topics", "/api/runs", "/api/solutions"):
            assert locked.get(path).status_code == 200
