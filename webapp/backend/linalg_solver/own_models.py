"""The reader's own models: who writes and who judges, for one question, on their key.

On the public server there is no GPU and no model of its own. The solver is the
app's (`solver.yaml`: the index, the prompts, the loop, the caps, the CAS), built
on the server itself; the reader names the model that writes and the one that
judges, with their own key. Nothing here is a thesis figure.

**Two providers, the same protocol** (chat completions), each a section of
`own_models.yaml`:

- *OpenRouter*: any model it serves, paid on the reader's key; the page shows
  prices and what is left on the key.
- *NVIDIA* (build.nvidia.com): free with a key, limited in requests per minute
  rather than in money --- so no credit to show, and more patience on a 429,
  which the loop's many calls per question will meet.

The judge defaults to the thesis's fixed one (D111), the same Nemotron on either
provider --- on NVIDIA's it is the very endpoint RQ3 judged with --- so a verdict
still reads like a run's; the reader may pick another.

**The key lives in memory for one question**, as in `providers.py`: it arrives in
`X-Provider-Key`, is held by the two backends built for that question, and never
reaches a log, a file or a hash.
"""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from linalg_rag.models.chat_backend import BackendError
from linalg_solver.providers import SessionKeyBackend

__all__ = [
    "OWN_MODELS_CONFIG",
    "OWN_MODELS_ENV",
    "ModelCatalog",
    "OwnModels",
    "Provider",
    "credit",
    "enabled",
    "load_own_models",
    "provider_backend",
    "valid_model_id",
]

#: The switch: the server builds the solver itself and readers bring their models.
OWN_MODELS_ENV = "LINALG_SOLVER_OWN_MODELS"
OWN_MODELS_CONFIG = Path("webapp/config/own_models.yaml")

#: A model id as the providers write them: `vendor/model:tag`.
_MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@~+-]{0,199}$")
#: A provider's listings are a few hundred kilobytes; past this, it is not one.
_MAX_RESPONSE = 8 * 1024 * 1024


def enabled(environ: Mapping[str, str]) -> bool:
    return environ.get(OWN_MODELS_ENV, "").strip().lower() in ("1", "true", "yes")


@dataclass(frozen=True)
class Provider:
    """One section of `own_models.yaml`."""

    #: The section's name, which is also the `generator` a question names.
    name: str
    base_url: str
    judge: str
    suggested: tuple[str, ...]
    timeout_s: float
    retries: int
    #: Whether the provider tells a key what is left on it (OpenRouter's `/key`).
    credit: bool


@dataclass(frozen=True)
class OwnModels:
    """What `own_models.yaml` declares: the providers, in the order the page offers them."""

    providers: Mapping[str, Provider]


def load_own_models(root: Path) -> OwnModels | None:
    """The config, or `None` when this machine has none (the feature is then off)."""
    try:
        data = yaml.safe_load((root / OWN_MODELS_CONFIG).read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return None
    providers = {name: _provider(name, block or {}) for name, block in data.items()}
    if not providers:
        raise ValueError(f"{OWN_MODELS_CONFIG} declares no provider")
    return OwnModels(providers=providers)


def _provider(name: str, block: Mapping[str, Any]) -> Provider:
    suggested = tuple(str(m) for m in block.get("suggested") or ())
    judge = str(block.get("judge", ""))
    if not suggested or not all(valid_model_id(m) for m in (*suggested, judge)):
        raise ValueError(f"{OWN_MODELS_CONFIG}, {name}: every model id must be a valid one")
    return Provider(
        name=name,
        base_url=str(block["base_url"]).rstrip("/"),
        judge=judge,
        suggested=suggested,
        timeout_s=float(block.get("timeout_s", 300.0)),
        retries=int(block.get("retries", 0)),
        credit=bool(block.get("credit", False)),
    )


def valid_model_id(model: str) -> bool:
    return bool(_MODEL_ID.fullmatch(model))


def provider_backend(
    provider: Provider, model: str, key: str, *, transport: Any = None
) -> SessionKeyBackend:
    """One model of `provider`, for one question, on the reader's key."""
    if not key:
        raise BackendError(f"no {provider.name} key was given for this question")
    if not valid_model_id(model):
        raise ValueError(f"{model!r} is not a model id")
    return SessionKeyBackend(
        key=key,
        base_url=provider.base_url,
        model_id=model,
        model_version=model,
        timeout_s=provider.timeout_s,
        retries=provider.retries,
        transport=transport,
    )


# ---------------------------------------------------------------------------
# What a provider says about a key, and which models it serves
# ---------------------------------------------------------------------------


Fetch = Callable[[str, str], Any]


def _get_json(url: str, key: str) -> Any:  # pragma: no cover - needs the network
    headers = {"Accept": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            return json.loads(response.read(_MAX_RESPONSE))
    except urllib.error.HTTPError as exc:
        raise BackendError(f"HTTP {exc.code}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise BackendError(f"no answer: {exc}") from exc


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def credit(provider: Provider, key: str, fetch: Fetch = _get_json) -> dict[str, float | None]:
    """The key's limit and spend, and the account's balance where the key may read it.

    USD, as OpenRouter reports them. `/credits` is the account's, and some keys
    may not read it: then the balance is unknown, never guessed from the key's.
    """
    if not provider.credit:
        raise BackendError(f"{provider.name} does not report what is left on a key")
    if not key:
        raise BackendError(f"no {provider.name} key")
    data = (fetch(f"{provider.base_url}/key", key) or {}).get("data") or {}
    shown: dict[str, float | None] = {
        "limit": _number(data.get("limit")),
        "limit_remaining": _number(data.get("limit_remaining")),
        "usage": _number(data.get("usage")),
        "usage_daily": _number(data.get("usage_daily")),
        "balance": None,
    }
    try:
        account = (fetch(f"{provider.base_url}/credits", key) or {}).get("data") or {}
    except BackendError:
        return shown
    total, used = _number(account.get("total_credits")), _number(account.get("total_usage"))
    if total is not None and used is not None:
        shown["balance"] = total - used
    return shown


class ModelCatalog:
    """A provider's models, with their prices where it gives them, read at most once
    every `ttl_s`.

    The page offers them as suggestions; the price per million tokens is what lets
    a reader see what a question will cost before asking it.
    """

    def __init__(
        self, provider: Provider, fetch: Fetch = _get_json, ttl_s: float = 6 * 3600
    ) -> None:
        self.provider, self.fetch, self.ttl_s = provider, fetch, ttl_s
        self._lock = threading.Lock()
        self._models: list[dict[str, Any]] = []
        self._read_at = -float("inf")

    def models(self) -> list[dict[str, Any]]:
        with self._lock:
            if time.monotonic() - self._read_at < self.ttl_s:
                return self._models
            try:
                answer = self.fetch(f"{self.provider.base_url}/models", "") or {}
            except BackendError:
                return self._models  # the last good listing, or none
            self._models = [m for m in map(_model, answer.get("data") or []) if m is not None]
            self._read_at = time.monotonic()
            return self._models


def _model(entry: Any) -> dict[str, Any] | None:
    """One model, prices in USD per million tokens when given; `None` for what is not one."""
    if not isinstance(entry, dict) or not valid_model_id(str(entry.get("id", ""))):
        return None
    pricing = entry.get("pricing") or {}

    def per_million(field: str) -> float | None:
        try:
            return round(float(pricing[field]) * 1_000_000, 4)
        except (KeyError, TypeError, ValueError):
            return None

    return {
        "id": str(entry["id"]),
        "name": str(entry.get("name") or entry["id"]),
        "prompt": per_million("prompt"),
        "completion": per_million("completion"),
    }
