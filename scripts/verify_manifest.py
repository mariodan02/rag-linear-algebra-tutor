#!/usr/bin/env python3
"""Verify local corpus files against ``data/MANIFEST.md``.

Thin CLI wrapper: the logic lives in :mod:`linalg_rag.corpus_manifest` so it is
importable and testable rather than trapped in a script.

    make manifest
    python scripts/verify_manifest.py --data-dir data --strict

Exit codes: 0 verified, 1 mismatch or missing file, 2 malformed manifest.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running from a checkout without installing the package first.
_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from linalg_rag.corpus_manifest import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
