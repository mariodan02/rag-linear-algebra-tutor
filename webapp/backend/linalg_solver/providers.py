"""A commercial generator for one live question, with the key the reader typed.

The solver runs on the GPU node with Nemotron, which writes the solution and
judges it. A reader may instead have the solution written by the commercial
model RQ5 measured (GPT-5.2 through OpenRouter), paying with their own key. The
judge stays Nemotron, as in RQ5 (D111): one fixed judge for every generator.

**The endpoint is RQ5's, not a new one.** Everything but the key is read from
`experiments/rq5_open_vs_commercial/commercial_retrieval.yaml` --- the model, the
version, the timeout, the routing fields that pin OpenRouter to one upstream
with no fallback and no data collection (D126). What was measured is what is
asked.

**The key lives in memory for one question.** It arrives in the `X-Provider-Key`
header, is held by the backend built for that question, and is dropped with it.
It is never written to disk, never logged, and never enters a config hash: the
backend's `_params` carry the variable's name that RQ5 declared, not the key.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from linalg_rag.config import load_experiment_config
from linalg_rag.models.chat_backend import BackendError, ChatCompletionsBackend

__all__ = ["COMMERCIAL_CONFIG", "SessionKeyBackend", "commercial_backend", "commercial_params"]

COMMERCIAL_CONFIG = Path("experiments/rq5_open_vs_commercial/commercial_retrieval.yaml")


class SessionKeyBackend(ChatCompletionsBackend):
    """`ChatCompletionsBackend` with its key passed in, not read from the environment."""

    def __init__(self, *, key: str, **params: Any) -> None:
        super().__init__(**params)
        self._key = key

    def _headers(self) -> dict[str, str]:
        if not self._key:
            raise BackendError("no API key was given for this question")
        return {"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"}


def commercial_params(root: Path) -> dict[str, Any] | None:
    """RQ5's commercial backend, as its config declares it; `None` without the config."""
    try:
        config = load_experiment_config(root / COMMERCIAL_CONFIG)
    except (OSError, ValueError):
        return None
    if config.llm_backend is None:
        return None
    return dict(config.llm_backend.params)


def commercial_backend(root: Path, key: str, *, transport: Any = None) -> SessionKeyBackend:
    """The backend for one question: RQ5's endpoint, the reader's key."""
    params: Mapping[str, Any] | None = commercial_params(root)
    if params is None:
        raise BackendError(f"{COMMERCIAL_CONFIG} is not on this machine")
    kept = {k: v for k, v in params.items() if k != "api_key_env"}
    # The name RQ5 declared stays in the provenance, so a solution records which
    # kind of key paid for it; the value never does.
    kept["api_key_env"] = params.get("api_key_env")
    return SessionKeyBackend(key=key, transport=transport, **kept)
