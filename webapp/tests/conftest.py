"""The web app's tests run from the repository root, whatever the caller's directory.

The system resolves its inputs --- `eval_sets/`, `data/`, `results/` --- against
the working directory, exactly as a run does, and the app does not change that.
These tests used to live in the root suite, which always ran there; now that they
are collected on their own, the directory is set once here instead of by habit.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True, scope="session")
def _from_the_repository_root() -> None:
    os.chdir(REPO)
