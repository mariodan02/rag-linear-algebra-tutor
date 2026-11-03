#!/usr/bin/env python3
"""Extract the corpus to a character stream plus inferred structural units.

    make extract

Reads ``data/MANIFEST.md``, verifies checksums, and runs the configured
extractor over each listed document, writing the extracted stream and its
fidelity report to a gitignored location.

The extractor backend is not chosen for you, and this script refuses to pick one
silently: which extractor read a document is a property of the run, and a
default here would put it outside the manifest. Pass ``--extractor`` naming a
kind registered in :mod:`linalg_rag.models.registry`.

**Not because extraction fidelity is an experimental variable of this thesis.**
It is not (D29): the two GAL books are authored LaTeX, no research question
compares extractors, and `PdfExtractor` is a capability rather than an arm.
Fidelity confounds everything downstream *for a source that arrives only as
rendered PDF*, which is the case this script keeps open, not one it measures.
An earlier version of this docstring said the opposite and pointed at a §3.3
comparison that is not being run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from linalg_rag.config import ComponentConfig  # noqa: E402
from linalg_rag.corpus_manifest import parse_manifest, verify_corpus  # noqa: E402
from linalg_rag.models.registry import build_component  # noqa: E402
from linalg_rag.safety import assert_not_versioned  # noqa: E402
from linalg_rag.types import SourceDocument  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="destination for extracted text (default: <data-dir>/extracted)",
    )
    parser.add_argument(
        "--extractor",
        default=None,
        help="registered extractor kind; required (no default backend is chosen)",
    )
    parser.add_argument(
        "--encoding",
        default=None,
        help="source encoding passed to the extractor (the GAL sources are "
        "ISO-8859-1 and the extractor refuses to guess)",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="skip checksum verification (not recommended: a substituted source "
        "file changes every downstream number invisibly)",
    )
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir) if args.output_dir else data_dir / "extracted"

    # Extracted text is corpus-derived: refuse a versioned destination outright.
    assert_not_versioned(output_dir, reason="extracted corpus text")

    if not args.skip_verify:
        summary = verify_corpus(data_dir)
        if not summary.ok:
            print(
                "corpus verification failed; refusing to extract. Run `make manifest` for details.",
                file=sys.stderr,
            )
            return 1

    if args.extractor is None:
        print(
            "No extractor selected, and this script refuses to pick one silently: "
            "which extractor read a document is a property of the run (D29). Pass "
            "--extractor <kind>; the GAL sources are authored LaTeX, so `latex` is "
            "the kind that reads their markup.",
            file=sys.stderr,
        )
        return 3

    params = {"encoding": args.encoding} if args.encoding else {}
    extractor = build_component("extractor", ComponentConfig(kind=args.extractor, params=params))
    if extractor is None:
        # Without this the script reached `extractor.extract` and died on an
        # AttributeError, which reads as a bug in the extractor rather than as
        # the missing optional dependency it is.
        print(
            f"extractor {args.extractor!r} did not build: its backend is registered but "
            "unavailable, which normally means an optional extra is not installed.",
            file=sys.stderr,
        )
        return 4
    entries = parse_manifest(data_dir / "MANIFEST.md")
    output_dir.mkdir(parents=True, exist_ok=True)

    for entry in entries:
        document = SourceDocument(
            document_id=entry.document_id,
            relative_path=entry.relative_path,
            sha256=entry.sha256,
            # Passed through, `None` and all: a LaTeX source has no pages until
            # it is compiled. This used to read `entry.pages or 1`, which put a
            # fabricated page count on every document in the corpus.
            page_count=entry.pages,
            title=entry.title,
            isbn=entry.isbn,
        )
        result = extractor.extract(document, data_dir / entry.relative_path)
        (output_dir / f"{entry.document_id}.txt").write_text(result.text, encoding="utf-8")
        (output_dir / f"{entry.document_id}.report.json").write_text(
            result.report.model_dump_json(indent=2), encoding="utf-8"
        )
        print(f"{entry.document_id}: {result.report.units_extracted} units")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
