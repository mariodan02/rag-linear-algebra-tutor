"""Pluggable model backends, selected by configuration alone.

RQ5 compares open-source and commercial models *at fixed architecture*. That
comparison is only valid if the rest of the system cannot tell which is running,
so no provider name appears in this package's interfaces --- backends are
registered under opaque keys and constructed from a ``ComponentConfig``.

No backend is registered by the scaffold. Registering one is a decision about
which model family the experiments run against, and it belongs to the
experiment, not to the frame.
"""

from __future__ import annotations

from linalg_rag.models.registry import (
    ComponentRegistry,
    UnknownComponentError,
    build_component,
    register_component,
    registry_for,
)

__all__ = [
    "ComponentRegistry",
    "UnknownComponentError",
    "build_component",
    "register_component",
    "registry_for",
]
