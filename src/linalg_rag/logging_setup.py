"""Logging configuration for runs and scripts.

Named ``logging_setup`` rather than ``logging`` so nothing in the package has to
think about shadowing the standard library.

Two project-specific constraints, otherwise this is ordinary logging:

* the run log lands **inside the run directory**, next to the manifest, so a log
  line can be attributed to the run that produced it;
* the log path is checked by the corpus-safety guard, because a log statement is
  one of the easiest ways to write extracted textbook text somewhere it should
  not be.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from linalg_rag.safety import assert_not_versioned

__all__ = ["LOG_FILENAME", "configure_logging", "get_logger"]

LOG_FILENAME = "run.log"
_ROOT_LOGGER_NAME = "linalg_rag"
_FORMAT = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"


def get_logger(name: str | None = None) -> logging.Logger:
    """Logger under the package namespace, so one config governs all of it."""
    if name is None or name == _ROOT_LOGGER_NAME:
        return logging.getLogger(_ROOT_LOGGER_NAME)
    return logging.getLogger(f"{_ROOT_LOGGER_NAME}.{name}")


def configure_logging(
    level: int | str = logging.INFO,
    *,
    run_dir: Path | None = None,
    stream: bool = True,
) -> logging.Logger:
    """Configure the package logger; optionally tee to ``<run_dir>/run.log``.

    Idempotent: existing handlers are removed first, so calling this twice in one
    process (a script that then starts a run) does not double every line.

    DESIGN: configures the ``linalg_rag`` logger rather than the root logger. A
    library that reconfigures the root logger silently changes the logging of
    whatever imports it, and this package is imported by notebooks and scripts
    that have their own settings. Rejected alternative: ``basicConfig``, which
    does exactly that.
    """
    logger = logging.getLogger(_ROOT_LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(_FORMAT)

    if stream:
        console = logging.StreamHandler(sys.stderr)
        console.setFormatter(formatter)
        logger.addHandler(console)

    if run_dir is not None:
        # A log line can carry corpus text; refuse a versioned destination for
        # the same reason every other corpus-derived write is refused.
        log_path = assert_not_versioned(Path(run_dir) / LOG_FILENAME, reason="run log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
