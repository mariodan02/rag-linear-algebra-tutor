"""Who may ask the model: personal access keys, kept on the server only as hashes.

The page can be public --- the course's exercises, the recorded solutions, the
runs --- while asking the model is not: every question spends a GPU node of a
cluster shared with other projects. So the live routes want a key, typed in the
page by whoever was given one (the author's supervisors, say), and sent in the
`X-Access-Key` header.

**The server never holds a key**, only its sha256, in `LINALG_SOLVER_ACCESS_HASHES`
(comma- or space-separated). One key per person means one can be revoked by
deleting its hash, without touching anyone else's. With no hash configured ---
the author's own laptop --- asking is open, as it always was.

This is a different lock from `api.API_KEY_ENV`: that one keeps the rest of the
cluster away from the API on the GPU node; this one decides which readers of the
page may put a question to the model.

    python -m linalg_solver.access        # a new key, and the hash to configure
"""

from __future__ import annotations

import hashlib
import re
import secrets
from collections.abc import Mapping

__all__ = ["ACCESS_ENV", "ACCESS_HEADER", "admits", "digest", "hashes", "new_key"]

ACCESS_ENV = "LINALG_SOLVER_ACCESS_HASHES"
ACCESS_HEADER = "X-Access-Key"

_HEX = re.compile(r"^[0-9a-f]{64}$")


def digest(key: str) -> str:
    return hashlib.sha256(key.strip().encode("utf-8")).hexdigest()


def hashes(environ: Mapping[str, str]) -> frozenset[str]:
    """The configured hashes; anything that is not a sha256 in hex is refused, not ignored."""
    configured = frozenset(re.split(r"[\s,]+", environ.get(ACCESS_ENV, "").strip().lower())) - {""}
    wrong = sorted(h for h in configured if not _HEX.match(h))
    if wrong:
        raise ValueError(f"{ACCESS_ENV} holds something that is not a sha256 in hex: {wrong[0]!r}")
    return configured


def admits(configured: frozenset[str], given: str | None) -> bool:
    """Whether `given` opens the live routes; with nothing configured, everyone may ask."""
    if not configured:
        return True
    if not given or not given.strip():
        return False
    candidate = digest(given)
    return any(secrets.compare_digest(candidate, known) for known in configured)


def new_key() -> tuple[str, str]:
    """A fresh key and its hash: the key goes to a person, the hash to the server."""
    key = secrets.token_urlsafe(24)
    return key, digest(key)


def main() -> None:  # pragma: no cover - a two-line helper for whoever deploys
    key, hashed = new_key()
    print(f"chiave, da dare a una persona:        {key}")
    print(f"hash, da aggiungere a {ACCESS_ENV}: {hashed}")


if __name__ == "__main__":  # pragma: no cover
    main()
