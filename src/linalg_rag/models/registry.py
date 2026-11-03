"""Registry that turns a config ``kind`` string into a component instance.

The indirection exists for one reason: ``kind`` is an opaque key, so pipeline
code never names a provider, a library, or a model family. Swapping the backend
is editing a YAML file, which is what RQ5 requires and what keeps RQ1's
embedding-model swap from touching pipeline logic.

DESIGN: a registry rather than importing a dotted path from the config. A dotted
path would let a config file instantiate arbitrary importable code and would
couple versioned configs to the module layout, so a refactor would silently
invalidate old configs.

Registration is an import side effect, and `linalg_rag/__init__` deliberately
imports nothing so that a machine which only aggregates results needs neither a
CAS nor a PDF stack. Those two facts together meant a config naming
`kind: sympy` failed with "none registered" --- for a real run as much as for a
smoke one --- because nothing had imported the module that registers it. So a
miss imports the modules for **that stage only**, from `IMPLEMENTATION_MODULES`,
which keeps the optional-extra split intact.
"""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from typing import Any, TypeVar

from linalg_rag.config import STAGE_FIELDS, ComponentConfig

__all__ = [
    "ComponentRegistry",
    "UnknownComponentError",
    "build_component",
    "register_component",
    "registry_for",
]

#: Where each stage's implementations live. Registration is an import side
#: effect, so a stage with no entry here can only be built by a caller that
#: imported the module itself.
IMPLEMENTATION_MODULES: dict[str, tuple[str, ...]] = {
    "extractor": ("linalg_rag.ingestion",),
    "chunker": ("linalg_rag.chunking.fixed_size", "linalg_rag.chunking.unit_aware"),
    "verifier": ("linalg_rag.verification.sympy_tool",),
    "agent": ("linalg_rag.models.scripted_stub", "linalg_rag.generation.prompted"),
    "validator": ("linalg_rag.models.scripted_stub", "linalg_rag.models.llm_judge"),
    "llm_backend": ("linalg_rag.models.scripted_stub", "linalg_rag.models.chat_backend"),
    "embedding_model": ("linalg_rag.models.scripted_stub", "linalg_rag.retrieval.embeddings"),
    "retriever": ("linalg_rag.retrieval.exact_index",),
}

T = TypeVar("T")


class UnknownComponentError(KeyError):
    """Raised when a config names a component kind nothing has registered."""


class ComponentRegistry:
    """Factories for one pipeline stage, keyed by opaque ``kind``."""

    def __init__(self, stage: str) -> None:
        self.stage = stage
        self._factories: dict[str, Callable[..., Any]] = {}

    def register(self, kind: str, factory: Callable[..., Any]) -> None:
        if kind in self._factories:
            raise ValueError(f"{self.stage} kind {kind!r} is already registered")
        self._factories[kind] = factory

    def available(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories))

    def build(
        self,
        config: ComponentConfig,
        *,
        backend: Any | None = None,
        embedding_model: Any | None = None,
    ) -> Any:
        """Construct the component named by ``config``.

        ``backend`` is offered to factories that declare ``REQUIRES_BACKEND``
        --- the LLM judge is one. It is injected rather than built by the
        component because a run has exactly one `llm_backend` stage, and a
        component that instantiated its own would put a second model inside a
        manifest that claims to describe one.

        ``embedding_model`` is offered on exactly the same terms to factories
        declaring ``REQUIRES_EMBEDDING_MODEL`` --- the retriever is one --- and
        the reason is the same argument, only sharper: two different embedders
        do not merely mislabel a manifest, they produce vectors that cannot be
        compared at all, so a retriever that built its own could silently score
        a query against a space nothing else in the run shares.
        """
        if config.kind not in self._factories:
            self._import_implementations()
        try:
            factory = self._factories[config.kind]
        except KeyError as exc:
            known = ", ".join(self.available()) or "(none registered)"
            raise UnknownComponentError(
                f"unknown {self.stage} kind {config.kind!r}. Registered: {known}. "
                f"Implementations for {self.stage!r} are imported on demand from "
                f"{IMPLEMENTATION_MODULES.get(self.stage, ())}; a new one has to be "
                "listed there or imported by the caller."
            ) from exc
        params = dict(config.params)
        if getattr(factory, "REQUIRES_BACKEND", False):
            if backend is None:
                raise UnknownComponentError(
                    f"{self.stage} kind {config.kind!r} needs the run's llm_backend, and "
                    "none was configured. Add an `llm_backend` stage to the config: a "
                    "judge without a model would otherwise be built and fail per item."
                )
            params["backend"] = backend
        if getattr(factory, "REQUIRES_EMBEDDING_MODEL", False):
            if embedding_model is None:
                raise UnknownComponentError(
                    f"{self.stage} kind {config.kind!r} needs the run's embedding_model, "
                    "and none was configured. Add an `embedding_model` stage to the "
                    "config: a retriever without one would be built and fail on the "
                    "first query."
                )
            params["embedding_model"] = embedding_model
        return factory(**params)

    def _import_implementations(self) -> None:
        """Import this stage's implementations, once, on first miss.

        Registration happens as an import side effect, so nothing is registered
        until something imports it --- and `linalg_rag/__init__` deliberately
        imports nothing, to keep a machine that only aggregates results from
        needing a CAS or a PDF stack. The consequence was that a config naming
        `kind: sympy` failed with "none registered", and it failed the same way
        for a real run as for a smoke one.

        Importing **only the stage being built** keeps the optional-extra split
        intact: building a chunker still pulls in no SymPy. A module that is not
        installed is skipped rather than raising, so the error the caller sees
        names the kind they asked for instead of an unrelated missing package.
        """
        for module in IMPLEMENTATION_MODULES.get(self.stage, ()):
            try:
                import_module(module)
            except ImportError:  # pragma: no cover - depends on which extras are installed
                continue


_REGISTRIES: dict[str, ComponentRegistry] = {
    stage: ComponentRegistry(stage) for stage in STAGE_FIELDS
}


def registry_for(stage: str) -> ComponentRegistry:
    try:
        return _REGISTRIES[stage]
    except KeyError as exc:
        raise UnknownComponentError(
            f"unknown pipeline stage {stage!r}; expected one of {STAGE_FIELDS}"
        ) from exc


def register_component(stage: str, kind: str) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Decorator registering a factory (usually the class itself) for ``kind``."""

    def decorator(factory: Callable[..., T]) -> Callable[..., T]:
        registry_for(stage).register(kind, factory)
        return factory

    return decorator


def build_component(
    stage: str,
    config: ComponentConfig | None,
    *,
    backend: Any | None = None,
    embedding_model: Any | None = None,
) -> Any | None:
    """Build one configured component, or ``None`` when the stage is unused."""
    if config is None:
        return None
    return registry_for(stage).build(config, backend=backend, embedding_model=embedding_model)
