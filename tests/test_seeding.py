"""Seed determinism.

A seed that is set but not recorded is indistinguishable from no seed at all, so
both halves are tested: the sequences repeat, and the ``SeedState`` says what was
actually seeded.
"""

from __future__ import annotations

import random

import pytest

from linalg_rag.seeding import set_global_seeds


def test_python_random_repeats_under_the_same_seed() -> None:
    set_global_seeds(1234)
    first = [random.random() for _ in range(5)]

    set_global_seeds(1234)
    second = [random.random() for _ in range(5)]

    assert first == second


def test_different_seeds_diverge() -> None:
    set_global_seeds(1)
    first = [random.random() for _ in range(5)]

    set_global_seeds(2)
    second = [random.random() for _ in range(5)]

    assert first != second


def test_state_reports_what_was_seeded() -> None:
    state = set_global_seeds(7)

    assert state.seed == 7
    assert state.python_random is True
    # numpy/torch flags mirror what is installed; the point is that the manifest
    # records the truth either way rather than claiming coverage it lacks.
    assert isinstance(state.numpy, bool)
    assert isinstance(state.torch, bool)


def test_state_carries_the_remote_backend_caveat() -> None:
    state = set_global_seeds(0)

    assert any("remote model backend" in caveat for caveat in state.caveats)


def test_negative_seed_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        set_global_seeds(-1)


def test_numpy_is_seeded_when_available() -> None:
    numpy = pytest.importorskip("numpy")

    set_global_seeds(99)
    first = numpy.random.rand(4).tolist()
    set_global_seeds(99)
    second = numpy.random.rand(4).tolist()

    assert first == second
