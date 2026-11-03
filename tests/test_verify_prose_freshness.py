"""A corpus_stats run older than the code it describes is not evidence.

The defect this pins, 2026-09-19: Chapter 3 said 288 U-MATH sub-answers for
twelve days after D72 had made the code count 274. The working copy held a run
from before D72 that also said 288, so a stale run and stale prose agreed and
every probe printed OK. `run_is_stale` asks git whether the run's commit and HEAD
differ over what the run reads, and `_corpus_run` refuses a stale run instead of
reading it.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    path = REPO / "scripts" / "verify_prose.py"
    spec = importlib.util.spec_from_file_location("verify_prose_freshness", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


prose = _load()


def _git(*args: str) -> str | None:
    found = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)
    return found.stdout.strip() if found.returncode == 0 else None


def _run(tmp_path: Path, commit: str | None) -> Path:
    run = tmp_path / "corpus_stats-x"
    run.mkdir()
    if commit is not None:
        (run / "run_manifest.json").write_text(
            json.dumps({"git": {"commit": commit}}), encoding="utf-8"
        )
    return run


def test_a_run_made_at_head_is_current(tmp_path: Path) -> None:
    head = _git("rev-parse", "HEAD")
    if head is None:
        pytest.skip("not a git checkout")
    assert prose.run_is_stale(_run(tmp_path, head)) is None


def test_a_run_from_before_the_inputs_changed_is_stale(tmp_path: Path) -> None:
    """7c007f9 predates D122's change to `agent/loop.py`, one of the run's inputs."""
    old = _git("rev-parse", "--verify", "--quiet", "7c007f9^{commit}")
    if old is None:
        pytest.skip("this checkout does not hold the history")
    found = prose.run_is_stale(_run(tmp_path, old))
    assert found is not None and "has changed since" in found


def test_a_run_without_a_manifest_is_not_read(tmp_path: Path) -> None:
    found = prose.run_is_stale(_run(tmp_path, None))
    assert found is not None and "no manifest" in found


def test_a_run_from_a_commit_git_does_not_know_is_not_read(tmp_path: Path) -> None:
    found = prose.run_is_stale(_run(tmp_path, "0" * 40))
    assert found is not None and "cannot compare" in found


def test_the_inputs_name_what_the_run_actually_reads() -> None:
    for relative in prose.CORPUS_RUN_INPUTS:
        # The books can be absent from a checkout; the other inputs are code.
        if relative == "data/raw" and not (REPO / relative).exists():
            continue
        assert (REPO / relative).exists(), relative
