"""`scripts/rq2_open_report.py`: D138's reading of RQ2 on the two open generators."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

from linalg_rag.config import load_experiment_config

REPO = Path(__file__).resolve().parent.parent


def _load() -> Any:
    spec = importlib.util.spec_from_file_location(
        "rq2_open_report", REPO / "scripts" / "rq2_open_report.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


report = _load()


@pytest.mark.parametrize("model", sorted(report.MODELS))
def test_it_reads_the_directories_the_configs_write(model: str) -> None:
    control, loop = report.arms_for(model)
    for arm, name in ((control, "control"), (loop, "loop")):
        config = load_experiment_config(REPO / f"experiments/rq2_open/{model}_{name}.yaml")
        assert arm.runs_dir.endswith(config.experiment_id)
    assert not control.agentic and loop.agentic


class _Arm:
    def __init__(self, commits: set[str]) -> None:
        self.commits = commits


def test_a_missing_arm_gets_no_verdict() -> None:
    assert "mancano" in report.refusal({report.rq2.LOOP: _Arm({"a"})})


def test_two_commits_get_no_verdict() -> None:
    loaded = {report.rq2.LOOP: _Arm({"a"}), report.rq2.CONTROL: _Arm({"b"})}
    assert "commit" in report.refusal(loaded)


def test_one_commit_is_read() -> None:
    loaded = {report.rq2.LOOP: _Arm({"a"}), report.rq2.CONTROL: _Arm({"a"})}
    assert report.refusal(loaded) is None
