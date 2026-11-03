"""Seed control across every stochastic library that may be present.

Recorded in the run manifest so a reported number can be re-derived. Note the
honest limit stated in ``SeedState.caveats``: seeding does not make a hosted
model backend deterministic, and pretending otherwise would misrepresent the
reproducibility of RQ2/RQ4/RQ5 results.
"""

from __future__ import annotations

import os
import random

from pydantic import Field

from linalg_rag.types import FrozenModel

__all__ = ["SeedState", "set_global_seeds"]


class SeedState(FrozenModel):
    """What was actually seeded, for the manifest."""

    seed: int
    python_random: bool = False
    numpy: bool = False
    torch: bool = False
    torch_cuda: bool = False
    pythonhashseed: str | None = None
    caveats: tuple[str, ...] = ()
    library_versions: dict[str, str] = Field(default_factory=dict)


def _try_seed_numpy(seed: int) -> tuple[bool, str | None]:
    try:
        import numpy as np
    except ImportError:
        return False, None
    np.random.seed(seed)
    return True, str(np.__version__)


def _try_seed_torch(seed: int) -> tuple[bool, bool, str | None]:
    try:
        import torch
    except ImportError:
        return False, False, None
    torch.manual_seed(seed)
    cuda_seeded = False
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        cuda_seeded = True
    return True, cuda_seeded, str(torch.__version__)


def set_global_seeds(seed: int, *, deterministic_torch: bool = False) -> SeedState:
    """Seed python, numpy and torch where available; report what was seeded.

    ``deterministic_torch`` is opt-in because it can change kernel selection and
    therefore both speed and, in edge cases, numerical results --- a change that
    must be a recorded experimental choice rather than a library default.

    DESIGN: returns a ``SeedState`` instead of returning ``None``. A seeding call
    whose effect is invisible cannot be recorded in the manifest, and an
    unrecorded seed is indistinguishable from no seed at all.
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")

    versions: dict[str, str] = {}
    caveats: list[str] = []

    random.seed(seed)

    numpy_ok, numpy_version = _try_seed_numpy(seed)
    if numpy_version:
        versions["numpy"] = numpy_version

    torch_ok, cuda_ok, torch_version = _try_seed_torch(seed)
    if torch_version:
        versions["torch"] = torch_version
    if torch_ok and deterministic_torch:
        import torch

        torch.use_deterministic_algorithms(True, warn_only=True)
        caveats.append("torch deterministic algorithms enabled (may change kernel selection)")

    hashseed = os.environ.get("PYTHONHASHSEED")
    if hashseed is None:
        caveats.append(
            "PYTHONHASHSEED is unset: string hashing varies between processes. Set it in "
            "the launch environment if any result depends on set/dict iteration order."
        )

    caveats.append(
        "Seeding does not make a remote model backend deterministic: sampling, "
        "batching and served model revisions are outside this process. Reproducibility "
        "of generation-dependent results rests on the recorded model_version, not on this seed."
    )

    return SeedState(
        seed=seed,
        python_random=True,
        numpy=numpy_ok,
        torch=torch_ok,
        torch_cuda=cuda_ok,
        pythonhashseed=hashseed,
        caveats=tuple(caveats),
        library_versions=versions,
    )
