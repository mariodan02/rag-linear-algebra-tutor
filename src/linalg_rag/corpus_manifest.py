"""Corpus provenance manifest: parsing and checksum verification.

``data/MANIFEST.md`` records where each source file under ``data/raw/`` came from
and its SHA-256. The sources are versioned beside it (D47), so the digests no
longer stand in for absent files: they pin *which* bytes every figure was
computed over, and a source edited in place is caught rather than silently
moving every number downstream.

Verification is loud on purpose. A silently substituted source file changes
extraction, chunking, retrieval and every downstream number, and it changes them
invisibly --- there is no later stage at which the substitution would announce
itself.

Manifest format (a markdown table, so the file stays readable in a diff)::

    | document_id | relative_path | sha256 | pages | title | isbn |
    |---|---|---|---|---|---|

Only ``document_id``, ``relative_path`` and ``sha256`` are required. Column order
is free; unknown columns are ignored.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

from pydantic import Field, field_validator

from linalg_rag.types import FrozenModel, validate_sha256

__all__ = [
    "CorpusManifestEntry",
    "ManifestFormatError",
    "VerificationSummary",
    "main",
    "parse_manifest",
    "sha256_of_file",
    "verify_corpus",
]

_REQUIRED_COLUMNS = ("document_id", "relative_path", "sha256")
_READ_BLOCK = 1 << 20


class ManifestFormatError(ValueError):
    """Raised when MANIFEST.md cannot be parsed."""


class CorpusManifestEntry(FrozenModel):
    """One row of the corpus manifest. Provenance only --- never text."""

    document_id: str
    relative_path: str
    sha256: str
    pages: int | None = Field(default=None, ge=1)
    title: str | None = None
    isbn: str | None = None
    note: str | None = None

    # Rejected at parse time, not later as a mismatch against every local file.
    _check_sha256 = field_validator("sha256")(validate_sha256)


class VerificationSummary(FrozenModel):
    """Outcome of checking local files against the manifest."""

    verified: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    mismatched: tuple[str, ...] = ()
    unlisted: tuple[str, ...] = ()  # files present locally but absent from the manifest

    @property
    def ok(self) -> bool:
        return not self.missing and not self.mismatched


def sha256_of_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(_READ_BLOCK):
            digest.update(block)
    return digest.hexdigest()


def _split_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _is_separator(cells: Sequence[str]) -> bool:
    return bool(cells) and all(set(cell) <= set("-: ") and "-" in cell for cell in cells)


def parse_manifest(manifest_path: str | Path) -> list[CorpusManifestEntry]:
    """Parse the markdown table in ``manifest_path``.

    A manifest with a header and no rows is valid: an empty corpus is a legitimate
    state (nothing downloaded yet), and rejecting it would make a fresh checkout
    fail for the wrong reason.
    """
    path = Path(manifest_path)
    if not path.is_file():
        raise ManifestFormatError(f"manifest not found: {path}")

    header: list[str] | None = None
    entries: list[CorpusManifestEntry] = []

    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line.startswith("|"):
            continue
        cells = _split_row(line)
        if _is_separator(cells):
            continue
        if header is None:
            header = [cell.lower().replace(" ", "_") for cell in cells]
            missing = [col for col in _REQUIRED_COLUMNS if col not in header]
            if missing:
                raise ManifestFormatError(
                    f"{path}: manifest table is missing required column(s): {missing}. "
                    f"Found: {header}"
                )
            continue

        if len(cells) != len(header):
            raise ManifestFormatError(
                f"{path}:{lineno}: row has {len(cells)} cells but the header has {len(header)}"
            )

        row = {key: value for key, value in zip(header, cells) if value not in ("", "-")}
        fields = CorpusManifestEntry.model_fields
        known = {key: value for key, value in row.items() if key in fields}
        try:
            # model_validate rather than **known: cells are strings and pydantic
            # coerces `pages` to int, which a keyword call cannot express.
            entries.append(CorpusManifestEntry.model_validate(known))
        except ValueError as exc:
            raise ManifestFormatError(f"{path}:{lineno}: {exc}") from exc

    if header is None:
        raise ManifestFormatError(
            f"{path}: no markdown table found. Expected a header row containing "
            f"{list(_REQUIRED_COLUMNS)}."
        )

    ids = [entry.document_id for entry in entries]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ManifestFormatError(f"{path}: duplicate document_id(s): {duplicates}")

    return entries


def _local_files(scan_root: Path) -> Iterable[Path]:
    if not scan_root.is_dir():
        return []
    return (p for p in sorted(scan_root.rglob("*")) if p.is_file())


def verify_corpus(
    data_dir: str | Path,
    manifest_path: str | Path | None = None,
    *,
    scan_subdir: str = "raw",
) -> VerificationSummary:
    """Check every manifest entry against the local file, and report extras.

    ``unlisted`` files are reported but do not by themselves make the summary
    fail: a file that is present without provenance is a bookkeeping gap, whereas
    a checksum mismatch is a corrupted experiment. The CLI's ``--strict`` flag
    promotes the former to a failure.
    """
    root = Path(data_dir)
    manifest = Path(manifest_path) if manifest_path else root / "MANIFEST.md"
    entries = parse_manifest(manifest)

    verified: list[str] = []
    missing: list[str] = []
    mismatched: list[str] = []
    listed_paths: set[Path] = set()

    for entry in entries:
        target = (root / entry.relative_path).resolve()
        listed_paths.add(target)
        if not target.is_file():
            missing.append(f"{entry.document_id}: {entry.relative_path} (not found)")
            continue
        actual = sha256_of_file(target)
        if actual.lower() != entry.sha256.lower():
            mismatched.append(
                f"{entry.document_id}: {entry.relative_path}\n"
                f"    expected {entry.sha256.lower()}\n"
                f"    actual   {actual}"
            )
        else:
            verified.append(entry.document_id)

    unlisted = [
        str(path.relative_to(root))
        for path in _local_files(root / scan_subdir)
        if path.resolve() not in listed_paths
    ]

    return VerificationSummary(
        verified=tuple(verified),
        missing=tuple(missing),
        mismatched=tuple(mismatched),
        unlisted=tuple(unlisted),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. Exit code 1 on any mismatch or missing file."""
    parser = argparse.ArgumentParser(
        description="Verify local corpus files against data/MANIFEST.md checksums."
    )
    parser.add_argument("--data-dir", default="data", help="corpus root (default: data)")
    parser.add_argument(
        "--manifest", default=None, help="manifest path (default: <data-dir>/MANIFEST.md)"
    )
    parser.add_argument(
        "--scan-subdir",
        default="raw",
        help="subdirectory scanned for unlisted files (default: raw)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="also fail when local files are present but absent from the manifest",
    )
    args = parser.parse_args(argv)

    try:
        summary = verify_corpus(args.data_dir, args.manifest, scan_subdir=args.scan_subdir)
    except ManifestFormatError as exc:
        print(f"MANIFEST ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"verified:   {len(summary.verified)}")
    for label, items in (
        ("MISSING", summary.missing),
        ("CHECKSUM MISMATCH", summary.mismatched),
        ("UNLISTED", summary.unlisted),
    ):
        for item in items:
            print(f"{label}: {item}", file=sys.stderr)

    if not summary.ok:
        print(
            "\nCorpus verification FAILED. Downstream results computed against these "
            "inputs are not reproducible and must not be used.",
            file=sys.stderr,
        )
        return 1
    if args.strict and summary.unlisted:
        print(
            "\nStrict mode: local corpus files have no manifest entry, so their "
            "provenance is unrecorded.",
            file=sys.stderr,
        )
        return 1

    print("corpus OK")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
