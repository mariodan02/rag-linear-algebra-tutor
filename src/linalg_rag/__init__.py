"""linalg_rag --- retrieval-augmented generation for Linear Algebra exercises.

Scaffolding for the experimental system described in the thesis: interfaces,
data models, configuration and reproducibility plumbing. Algorithmic content
(structure-aware chunking, the agent loop, the SymPy verifier) is implemented
separately; the seams for it are the protocols in :mod:`linalg_rag.protocols`.

Nothing is re-exported eagerly beyond the version: importing this package must
not pull in optional stacks (a CAS, an embedding backend) that a given machine
may not have installed.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
