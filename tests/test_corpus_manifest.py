"""Corpus manifest parsing and checksum verification.

A substituted source file changes every downstream number invisibly; this is the
only place that would notice. Fixtures use synthetic files, never corpus
material.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from linalg_rag.corpus_manifest import (
    ManifestFormatError,
    main,
    parse_manifest,
    sha256_of_file,
    verify_corpus,
)

_HEADER = "| document_id | relative_path | sha256 | pages |\n|---|---|---|---|\n"


def _make_corpus(root: Path, content: bytes = b"synthetic source file") -> str:
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "synthetic.txt").write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def _write_manifest(root: Path, rows: str) -> Path:
    path = root / "MANIFEST.md"
    path.write_text(f"# Synthetic manifest\n\n{_HEADER}{rows}", encoding="utf-8")
    return path


class TestParsing:
    def test_header_only_manifest_is_valid(self, tmp_path: Path) -> None:
        # A fresh checkout has no corpus downloaded yet; that is a legitimate state.
        assert parse_manifest(_write_manifest(tmp_path, "")) == []

    def test_rows_are_parsed(self, tmp_path: Path) -> None:
        digest = _make_corpus(tmp_path)
        path = _write_manifest(tmp_path, f"| doc-a | raw/synthetic.txt | {digest} | 3 |\n")

        entries = parse_manifest(path)

        assert len(entries) == 1
        assert entries[0].document_id == "doc-a"
        assert entries[0].pages == 3

    def test_missing_required_column_is_an_error(self, tmp_path: Path) -> None:
        path = tmp_path / "MANIFEST.md"
        path.write_text("| document_id | pages |\n|---|---|\n", encoding="utf-8")

        with pytest.raises(ManifestFormatError, match="missing required column"):
            parse_manifest(path)

    def test_no_table_at_all_is_an_error(self, tmp_path: Path) -> None:
        path = tmp_path / "MANIFEST.md"
        path.write_text("# Just prose, no table.\n", encoding="utf-8")

        with pytest.raises(ManifestFormatError, match="no markdown table"):
            parse_manifest(path)

    def test_duplicate_document_ids_are_rejected(self, tmp_path: Path) -> None:
        digest = _make_corpus(tmp_path)
        rows = (
            f"| doc-a | raw/synthetic.txt | {digest} | 1 |\n"
            f"| doc-a | raw/synthetic.txt | {digest} | 1 |\n"
        )

        with pytest.raises(ManifestFormatError, match="duplicate"):
            parse_manifest(_write_manifest(tmp_path, rows))

    def test_malformed_digest_is_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ManifestFormatError):
            parse_manifest(_write_manifest(tmp_path, "| doc-a | raw/x.txt | nothex | 1 |\n"))

    def test_ragged_row_is_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ManifestFormatError, match="cells"):
            parse_manifest(_write_manifest(tmp_path, "| doc-a | raw/x.txt |\n"))


class TestVerification:
    def test_matching_checksum_verifies(self, tmp_path: Path) -> None:
        digest = _make_corpus(tmp_path)
        _write_manifest(tmp_path, f"| doc-a | raw/synthetic.txt | {digest} | 1 |\n")

        summary = verify_corpus(tmp_path)

        assert summary.ok
        assert summary.verified == ("doc-a",)

    def test_tampered_file_is_reported_as_a_mismatch(self, tmp_path: Path) -> None:
        digest = _make_corpus(tmp_path)
        _write_manifest(tmp_path, f"| doc-a | raw/synthetic.txt | {digest} | 1 |\n")
        (tmp_path / "raw" / "synthetic.txt").write_bytes(b"different synthetic content")

        summary = verify_corpus(tmp_path)

        assert not summary.ok
        assert len(summary.mismatched) == 1
        assert "doc-a" in summary.mismatched[0]

    def test_absent_file_is_reported_as_missing(self, tmp_path: Path) -> None:
        _write_manifest(tmp_path, f"| doc-a | raw/absent.txt | {'0' * 64} | 1 |\n")

        summary = verify_corpus(tmp_path)

        assert not summary.ok
        assert len(summary.missing) == 1

    def test_unlisted_local_file_is_reported_but_does_not_fail(self, tmp_path: Path) -> None:
        digest = _make_corpus(tmp_path)
        _write_manifest(tmp_path, f"| doc-a | raw/synthetic.txt | {digest} | 1 |\n")
        (tmp_path / "raw" / "extra.txt").write_bytes(b"unlisted synthetic file")

        summary = verify_corpus(tmp_path)

        assert summary.ok  # provenance gap, not a corrupted experiment
        assert summary.unlisted == ("raw/extra.txt",)

    def test_sha256_helper_matches_hashlib(self, tmp_path: Path) -> None:
        content = b"synthetic bytes"
        target = tmp_path / "f.bin"
        target.write_bytes(content)

        assert sha256_of_file(target) == hashlib.sha256(content).hexdigest()


class TestCli:
    def test_exit_code_zero_when_verified(self, tmp_path: Path) -> None:
        digest = _make_corpus(tmp_path)
        _write_manifest(tmp_path, f"| doc-a | raw/synthetic.txt | {digest} | 1 |\n")

        assert main(["--data-dir", str(tmp_path)]) == 0

    def test_exit_code_one_on_mismatch(self, tmp_path: Path) -> None:
        _make_corpus(tmp_path)
        _write_manifest(tmp_path, f"| doc-a | raw/synthetic.txt | {'0' * 64} | 1 |\n")

        assert main(["--data-dir", str(tmp_path)]) == 1

    def test_strict_mode_fails_on_unlisted_files(self, tmp_path: Path) -> None:
        digest = _make_corpus(tmp_path)
        _write_manifest(tmp_path, f"| doc-a | raw/synthetic.txt | {digest} | 1 |\n")
        (tmp_path / "raw" / "extra.txt").write_bytes(b"unlisted")

        assert main(["--data-dir", str(tmp_path)]) == 0
        assert main(["--data-dir", str(tmp_path), "--strict"]) == 1

    def test_exit_code_two_on_malformed_manifest(self, tmp_path: Path) -> None:
        (tmp_path / "MANIFEST.md").write_text("no table here\n", encoding="utf-8")

        assert main(["--data-dir", str(tmp_path)]) == 2

    def test_repository_manifest_parses(self) -> None:
        # The committed data/MANIFEST.md must stay machine-readable, or
        # `make manifest` fails for the wrong reason on a fresh clone. Asserts
        # the shape of the rows, not how many there are: rows get added as the
        # corpus grows, and a test that counted them would fail on every
        # addition without catching anything.
        from linalg_rag.safety import repository_root

        root = repository_root()
        if root is None or not (root / "data" / "MANIFEST.md").is_file():
            pytest.skip("repository manifest not present")

        entries = parse_manifest(root / "data" / "MANIFEST.md")

        assert len({entry.document_id for entry in entries}) == len(entries)
        for entry in entries:
            assert len(entry.sha256) == 64
            assert not Path(entry.relative_path).is_absolute()
