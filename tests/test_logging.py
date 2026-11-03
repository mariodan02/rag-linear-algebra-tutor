"""Logging configuration."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from linalg_rag.logging_setup import LOG_FILENAME, configure_logging, get_logger
from linalg_rag.safety import CorpusLeakError, repository_root


def test_run_log_lands_next_to_the_manifest(tmp_path: Path) -> None:
    logger = configure_logging(run_dir=tmp_path, stream=False)
    logger.info("synthetic log line")

    assert "synthetic log line" in (tmp_path / LOG_FILENAME).read_text(encoding="utf-8")


def test_configuring_twice_does_not_duplicate_handlers(tmp_path: Path) -> None:
    configure_logging(run_dir=tmp_path, stream=False)
    logger = configure_logging(run_dir=tmp_path, stream=False)
    logger.info("once")

    lines = [ln for ln in (tmp_path / LOG_FILENAME).read_text(encoding="utf-8").splitlines() if ln]

    assert len(lines) == 1


def test_a_versioned_log_destination_is_refused() -> None:
    # A log line can carry corpus text, so the log path goes through the same
    # guard as every other corpus-derived write.
    root = repository_root()
    if root is None:
        pytest.skip("not in a repository checkout")

    with pytest.raises(CorpusLeakError):
        configure_logging(run_dir=root / "src", stream=False)


def test_package_logger_does_not_touch_the_root_logger(tmp_path: Path) -> None:
    before = list(logging.getLogger().handlers)

    configure_logging(run_dir=tmp_path, stream=False)

    assert logging.getLogger().handlers == before
    assert get_logger("chunking").name == "linalg_rag.chunking"
