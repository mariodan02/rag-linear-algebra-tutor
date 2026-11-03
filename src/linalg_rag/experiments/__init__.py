"""Experiment entry points, one per research question.

The runner in :mod:`linalg_rag.experiments.run` does the invariant part --- load
and validate config, seed, refuse a dirty tree, write the manifest, build the
configured components --- and then hands control to a registered per-RQ
procedure. None is registered by the scaffold: what an experiment *does* is the
experimental logic, not the frame.

Import ``RunContext`` and ``register_experiment`` from
:mod:`linalg_rag.experiments.run` directly. Nothing is re-exported here, so that
``python -m linalg_rag.experiments.run`` does not import the module twice.
"""

from __future__ import annotations

__all__: list[str] = []
