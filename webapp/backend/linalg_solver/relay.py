"""Live questions forwarded to the solver on the GPU node, from a server that has no model.

The public server (a VPS) serves the page and the recorded runs, and cannot
build the solver: that wants bge-m3, hence torch, and a GPU. The solver runs on the
cluster's node (`webapp/hpc/serve_nemotron.sbatch`), and during a live window the
author's laptop, which holds the VPN and the cluster credentials, carries it to
the server with a reverse SSH tunnel (`webapp/scripts/vps_tunnel.sh`). The
server then sees the node's API on a local port, and this module forwards the
live routes to it.

**Nothing is decided here either.** The server checks the reader's access key
(`access.py`) before anything is forwarded; the node's API wants its own key,
which this module adds and which the tunnel script leaves in a 600 file. The
file is read on every request, so a tunnel reopened with a new job's key works
without restarting the server. When nothing answers, the page is told replay,
and falls back to the recorded runs on its own.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

__all__ = ["UPSTREAM_ENV", "UPSTREAM_KEY_ENV", "Unreachable", "Upstream"]

#: Where the node's API answers on this server, e.g. http://127.0.0.1:8766.
UPSTREAM_ENV = "LINALG_SOLVER_LIVE_UPSTREAM"
#: The file holding the node's API key, written by the tunnel script.
UPSTREAM_KEY_ENV = "LINALG_SOLVER_LIVE_UPSTREAM_KEY_FILE"


class Unreachable(Exception):
    """No solver answers at the other end of the tunnel: the window is closed."""


@dataclass(frozen=True)
class Upstream:
    url: str
    key_file: Path | None

    @classmethod
    def from_environ(cls, environ: Mapping[str, str]) -> Upstream | None:
        url = environ.get(UPSTREAM_ENV, "").strip().rstrip("/")
        if not url:
            return None
        key_file = environ.get(UPSTREAM_KEY_ENV, "").strip()
        return cls(url=url, key_file=Path(key_file) if key_file else None)

    def _headers(self) -> dict[str, str]:
        if self.key_file is None:
            return {}
        try:
            key = self.key_file.read_text(encoding="utf-8").strip()
        except OSError:
            return {}
        return {"Authorization": f"Bearer {key}"} if key else {}

    def status(self) -> dict[str, Any]:
        """The node's `/api/status`; raises `Unreachable` when the window is closed."""
        try:
            response = httpx.get(f"{self.url}/api/status", headers=self._headers(), timeout=5.0)
        except httpx.HTTPError as exc:
            raise Unreachable(str(exc)) from exc
        if response.status_code != 200:
            raise Unreachable(f"the node's API answered {response.status_code}")
        body: dict[str, Any] = response.json()
        return body

    def live_status(self) -> dict[str, Any]:
        """The node's `/api/live`; raises `Unreachable` when the window is closed."""
        try:
            response = httpx.get(f"{self.url}/api/live", headers=self._headers(), timeout=3.0)
        except httpx.HTTPError as exc:
            raise Unreachable(str(exc)) from exc
        if response.status_code != 200:
            raise Unreachable(f"the node's API answered {response.status_code}")
        body: dict[str, Any] = response.json()
        return body

    def post_json(self, path: str, body: Mapping[str, Any] | None = None) -> tuple[int, Any]:
        try:
            response = httpx.post(
                f"{self.url}{path}", headers=self._headers(), json=body, timeout=10.0
            )
        except httpx.HTTPError as exc:
            raise Unreachable(str(exc)) from exc
        return response.status_code, response.json()

    def stream(
        self, path: str, body: Mapping[str, Any], extra: Mapping[str, str] | None = None
    ) -> tuple[int, Any, Iterator[bytes]]:
        """Open a streamed POST: its status, its JSON error if any, and the bytes if 200.

        The status is read before anything is sent back, so a refusal upstream
        (busy, not built, a bad request) reaches the page as that refusal and not
        as a broken stream.
        """
        client = httpx.Client(timeout=httpx.Timeout(10.0, read=None))
        try:
            request = client.build_request(
                "POST",
                f"{self.url}{path}",
                json=dict(body),
                headers={**self._headers(), **(extra or {})},
            )
            response = client.send(request, stream=True)
        except httpx.HTTPError as exc:
            client.close()
            raise Unreachable(str(exc)) from exc
        if response.status_code != 200:
            response.read()
            detail = response.json().get("detail") if response.content else None
            response.close()
            client.close()
            return response.status_code, detail, iter(())

        def chunks() -> Iterator[bytes]:
            try:
                yield from response.iter_raw()
            finally:
                response.close()
                client.close()

        return 200, None, chunks()
