#!/usr/bin/env python3
"""Phase 1 --- download and prepare the external evaluation benchmarks.

    python scripts/prepare_datasets.py --data-dir data

Produces, under ``<data-dir>/raw/``:

* ``umath_algebra_test.csv``            --- ``toloka/u-math``, split ``test``,
                                            filtered to ``subject == "algebra"``
* ``ugmath_linear_algebra_test.csv``    --- ``UGMathBench/ugmathbench``, config
                                            ``Linear_algebra``, split ``test``

**List-valued columns are written as JSON, not as numpy reprs.** This is not a
stylistic choice. ``pandas.to_csv`` writes a numpy array column through
``str()``, which produces ``"['=' '-6' '=' '-5']"`` --- space separated, no
commas. Read back with ``ast.literal_eval`` that yields ``['=-6=-5']``: **one**
element instead of four, because Python concatenates adjacent string literals.
It does not raise. Every downstream count of "how many sub-answers did the model
get right" would be silently wrong. ``options_v*`` is worse still: it contains
nested ``array(..., dtype=object)`` reprs that do not parse at all.

So the array columns are JSON-encoded on the way out, and
``linalg_rag.evaluation.benchmarks`` decodes them on the way back in.

Re-running overwrites files whose SHA-256 is recorded in ``data/MANIFEST.md``,
which is why the script refuses to overwrite without ``--force`` and prints the
new digests for you to paste into the manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from linalg_rag.safety import assert_not_versioned  # noqa: E402

UMATH_REPO = "toloka/u-math"
UMATH_SUBJECT = "algebra"
UMATH_FILENAME = "umath_algebra_test.csv"

UGMATH_REPO = "UGMathBench/ugmathbench"
UGMATH_CONFIG = "Linear_algebra"
UGMATH_FILENAME = "ugmath_linear_algebra_test.csv"

# Columns holding sequences. Written as JSON so they survive the CSV round trip.
UGMATH_LIST_COLUMNS = tuple(
    f"{base}_v{variant}" for variant in (1, 2, 3) for base in ("answer", "answer_type", "options")
)


def _jsonable(value: Any) -> Any:
    """Convert numpy / nested-array values into JSON-serialisable Python.

    Recursive because ``options_v*`` holds arrays of arrays.
    """
    if value is None:
        return None
    if hasattr(value, "tolist"):  # numpy array or scalar
        return _jsonable(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    return value


def _encode_list_columns(frame: Any, columns: tuple[str, ...]) -> Any:
    for column in columns:
        if column in frame.columns:
            frame[column] = frame[column].map(
                lambda v: json.dumps(_jsonable(v), ensure_ascii=False)
            )
    return frame


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def _write(frame: Any, target: Path, *, force: bool) -> bool:
    """Write ``frame`` to ``target``; return False if it was skipped."""
    if target.exists() and not force:
        print(
            f"SKIP {target} already exists. Its SHA-256 is recorded in "
            "data/MANIFEST.md; re-download with --force and update the manifest.",
            file=sys.stderr,
        )
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=False)
    return True


def prepare_umath(raw_dir: Path, *, force: bool) -> Path | None:
    from datasets import load_dataset

    target = raw_dir / UMATH_FILENAME
    if target.exists() and not force:
        _write(None, target, force=force)  # prints the skip message
        return None

    frame = load_dataset(UMATH_REPO, split="test").to_pandas()
    total = len(frame)
    frame = frame[frame["subject"] == UMATH_SUBJECT].reset_index(drop=True)

    # Reported, not silently dropped: items carrying an image are not answerable
    # from text alone, and whichever way they are handled the count belongs in
    # the results, or the denominator is wrong.
    with_image = int(frame["has_image"].astype(bool).sum()) if "has_image" in frame else 0
    print(f"{UMATH_REPO}: {total} rows -> {len(frame)} with subject={UMATH_SUBJECT!r}")
    print(f"  of which has_image=True: {with_image} (not answerable from text alone)")

    _write(frame, target, force=force)
    return target


def prepare_ugmath(raw_dir: Path, *, force: bool) -> Path | None:
    from datasets import load_dataset

    target = raw_dir / UGMATH_FILENAME
    if target.exists() and not force:
        _write(None, target, force=force)
        return None

    frame = load_dataset(UGMATH_REPO, UGMATH_CONFIG, split="test").to_pandas()
    frame = _encode_list_columns(frame, UGMATH_LIST_COLUMNS)
    print(f"{UGMATH_REPO} [{UGMATH_CONFIG}]: {len(frame)} items, 3 variants each")
    print("  list columns JSON-encoded; a numpy repr would not round-trip (see module docstring)")

    _write(frame, target, force=force)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument(
        "--force", action="store_true", help="overwrite existing files and reprint checksums"
    )
    parser.add_argument(
        "--only", choices=("umath", "ugmath"), default=None, help="prepare only one dataset"
    )
    args = parser.parse_args(argv)

    raw_dir = Path(args.data_dir) / "raw"
    # Benchmark data is gitignored corpus-adjacent material: refuse a versioned
    # destination outright rather than discovering it at `git add` time.
    assert_not_versioned(raw_dir, reason="benchmark datasets")

    try:
        import datasets  # noqa: F401
    except ImportError:
        print(
            "The 'datasets' package is required. Install with:\n    pip install -e \".[data]\"",
            file=sys.stderr,
        )
        return 2

    written: list[Path] = []
    if args.only in (None, "umath") and (
        (path := prepare_umath(raw_dir, force=args.force)) is not None
    ):
        written.append(path)
    if args.only in (None, "ugmath") and (
        (path := prepare_ugmath(raw_dir, force=args.force)) is not None
    ):
        written.append(path)

    if written:
        print("\nPaste these into data/MANIFEST.md (the digests it checks):")
        for path in written:
            print(f"  {path.name}: {_sha256(path)}")
        print("\nAlso record the Hub revision each export came from: the digest pins")
        print("the local file, but not which upstream commit produced it.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
